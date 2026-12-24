# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The EXACT periodic dense heads on the release path (``model.dense_periodic: image_sum``; sm100, sm_90, sm_80: registry route data
``PERIODIC_DENSE_RELEASE_ARCHS``).

The dense head group's score of a pair is a sum over every periodic image inside the layer's dense cutoff ``c1`` (up to 30 A,
larger than the ~21 A liquid boxes), not the min-image. CONTRACT V3 (the FOLD): the tiles route scores every image
inside ``c1`` with taper ``t = 1`` (one weighted logsumexp in ``lb``: the build's core predicate is ``d^2 <= c1^2``), so it computes a DIFFERENT
function from canonical execution (``image_sum``), which keeps the taper ``t(d) < 1`` on the shell ``c1 - delta < d < c1`` (canonical execution's list kernels have it
compiled in). The gap is the band effect, measured on the shipped exports at <= 4.1e-9 ``dF_max / F_rms`` and <= 2.4e-8
relative stress (mid, ~1k water box).

ONE route (``OptimizedOptions.periodic_route``: ``auto`` / ``tiles``, :func:`resolve_periodic_route`): TILES (:class:`PeriodicTileAttn`; sm100,
sm90, sm80): the exact-keep tile tables (``_kernels/<arch>/periodic_pair_tiles_build`` / ``_build_bwd``) + the dense attention over them
(``attn_dense_periodic_tiles_fwd`` / ``_bwd`` / ``_bwd_bf16``), up to :func:`tiles_max_rows` padded rows and :data:`TILES_DENSE_HEADS` dense
heads. It is the only periodic dense route.

Outside the tiles' range (or where the tiles bundles do not load: no CUDA, ``kernel_impl: reference``) the call is REFUSED, typed
(``periodic_tiles_size`` / ``periodic_tiles_heads`` / ``periodic_route_tiles_unavailable``; the runtime raises :class:`PeriodicDenseRouteRefused`;
canonical execution serves only under ``release_bundles='reference'``). The geometry glue (``_kernels/<arch>/periodic_dense_geometry/kernel/common/periodic_tables_glue.py``, loaded by
:mod:`..periodic_tables`) is the tiles route's per-atom layout / wrap / stress-finish kernel.

The step is :class:`PeriodicDenseStep`: the :class:`~.periodic_dense_step.ExternalGeometryStep` machinery (embedding -> layer stack -> head, and the
gradient head's backward chain) over the square geometry of the home atoms (rows = key columns, :func:`build_home_geometry`); ``PeriodicDenseStep._virial``
is the step's strain-virial buffer (the tiles' ``cell^T dcell``).

Single periodic system per call (``P = S = 1``), ``n`` padded to a multiple of 128 with ``sid = -1`` rows, dense heads live
(one dataset). The wide embedding group runs as list math over the lattice list (exact: every wide clamped cutoff < the list
cutoff, else refused). Eager; the layer stack is capturable given a fixed geometry (``capture_layers``).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import weakref
from types import SimpleNamespace

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import (
    cell_geometry_reference,
)
from nvalchemi_models.models.chi._backends.cute.layers import strided_copy as _SC
from nvalchemi_models.models.chi._backends.cute.periodic_dense import geometry as _PT
from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as _TL
from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import (  # noqa: F401 (LONG_RANGE_LIST_MARGIN, FUSED_EMBEDDING_LONG_RANGE_FROM_LIST: re-export)
    FUSED_EMBEDDING_LONG_RANGE_FROM_LIST,
    LONG_RANGE_LIST_MARGIN,
    ExternalGeometryStep,
    ListCapacityExceeded,
    PeriodicGeometry,
    StepOutputs,
    _long_range_cutoffs,
    _wrapped,
    image_lists,
    image_lists_live,
    list_call_rows,
    list_cutoff_eff,
    list_width,
    local_rect_tile_csr,
)
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    BundleUnsupported,
    MemoryBudgetExceeded,
)
from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import count_graph
from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import (
    release_all as _release_all,
)
from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import (
    release_retired as _release_retired,
)
from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import (
    side_stream as _side_stream,
)
from nvalchemi_models.models.chi._geometry.lattice_geom import wrap_positions
from nvalchemi_models.models.chi._kernels._operations import PERIODIC_DENSE_RELEASE_ARCHS

__all__ = [
    "ROUTE_LOG",
    "PeriodicDenseStep",
    "build_home_geometry",
    "periodic_dense_arch_ok",
]

_log = logging.getLogger(__name__)

LOG2E = 1.4426950408889634
# BundleUnsupported.code: the tiles route refused a model whose dense-head mask is not unit (the forward writes its output without a head-mask product)
PERIODIC_TILES_MASK_NOT_UNIT = "periodic_tiles_mask_not_unit"
# BundleUnsupported.code: the tiles backward got a dpos the tables-backward bundle cannot accumulate into (not fp32 contiguous)
PERIODIC_TILES_DPOS_LAYOUT = "periodic_tiles_dpos_layout"
# BundleUnsupported.code: a kernel-mode CUDA call of the periodic dense route whose installed kernel (dense forward, table build / backward / glue) did not
# load: refused, never the torch stand-in. The stand-ins stay the CPU / ``kernel_impl: reference`` route and the tests' oracle.
PERIODIC_DENSE_KERNEL_UNAVAILABLE = _PT.PERIODIC_DENSE_KERNEL_UNAVAILABLE
# BundleUnsupported.code: the FUSED_EMBEDDING rows refused ``fused_embedding_long_range_from_list`` on a native CUDA pipeline: never the ``long_range_via_list`` torch shortcut
# (``periodic_dense_step.FUSED_EMBEDDING_LONG_RANGE_FROM_LIST``, imported above: one code for the direct and the gradient embedding)


# stage -> the route that served it last (and whether a torch fallback served it); the gate and the route audit read it
ROUTE_LOG: dict[str, str] = {}


def _route(stage: str, route: str) -> None:
    if ROUTE_LOG.get(stage) != route:
        ROUTE_LOG[stage] = route
        _log.warning("periodic dense %s: %s", stage, route)


INT32_MAX = 2**31 - 1


TILES_MAX_ROWS = 32768  # the v3 bundles' validated range: the forward's kept lists (LMAX 1024 = N / 32) and the backward's dK / dV
# lists (SLCAP 256 row tiles) both end at 32,768 rows, each refused in its run(); gated by the exact-replica + tiles-vs-copies cells up to 31,968
# atoms. The old 16,384 hid the forward's silent clamp at 512 kept tiles


# sm100 high-precision: the fp32 backward's row-tile lists hold 512 tiles (periodic_bwd_six_term_large_n SLCAP) and the forward's kept lists
# are checked on the built tables past 32,768 rows (``_check_tile_lists``: typed periodic_tiles_list_overflow). The default-class bf16 backward keeps
# TILES_MAX_ROWS (one thread per row tile of a 256-thread CTA builds its column lists), as do sm90 / sm80.
TILES_HIGH_PRECISION_SM100_MAX_ROWS = 65536


def _sm100(device) -> bool:
    if device is None:
        return False
    d = torch.device(device)
    return d.type == "cuda" and torch.cuda.get_device_capability(d)[0] == 10


def tiles_max_rows(precision: str | None = None, device=None, head_kind: str | None = None) -> int:
    """The tiles route's row limit: 65,536 on sm100 for the high-precision gradient heads and for direct heads (forward only: no backward list
    bound, the forward's kept lists checked on the tables), else 32,768."""
    cap = (
        TILES_HIGH_PRECISION_SM100_MAX_ROWS
        if _sm100(device) and (precision == "high_precision" or head_kind == "direct")
        else TILES_MAX_ROWS
    )
    return cap


def check_tile_lists(n: int, kept_max: int) -> None:
    """Past 32 x the forward's LMAX rows the kept column tiles of one row tile are no longer bounded by N / 32: the built tables' maximum
    (``kept_max``) must fit the forward's shared lists, or the call refuses typed before any launch (the forward would clamp the list)."""
    if n > 32 * _TL.FWD_LMAX and kept_max > _TL.FWD_LMAX:
        raise BundleUnsupported(
            f"periodic dense tiles: a row tile keeps {kept_max} column tiles (the forward's lists hold {_TL.FWD_LMAX}; {n} rows)",
            "periodic_tiles_list_overflow",
        )


TILES_DENSE_HEADS = 12  # the v3 bundles' validated dense head count: a student's 4 / 8 heads are padded to 12 except where a bundle runs the call's head count (the sm100 forward: periodic_tiles.fwd_takes_call_heads; the sm80 / sm90 default-class forward: fwd_call_heads_arch; the sm80 / sm100 fp32 backward: bwd_takes_call_heads)


# A100 high-precision tiles backward (fp32, kernel/sm80): served to 16,384 rows; the kernel's N > 16384 engine is not gated;
# larger A100 high-precision rows refuse typed here.
HA_SM80_HIGH_PRECISION_TILES_MAX_ROWS = 16384


def check_tiles_size(
    rows: int,
    dense_heads: int = TILES_DENSE_HEADS,
    device=None,
    precision: str | None = None,
    head_kind: str | None = None,
) -> None:
    """Plan-time refusal of the TILES route outside the v3 bundles' validated range (``rows`` the 128-padded atom count, ``dense_heads`` the dense head count): a typed refusal
    (``periodic_tiles_size`` / ``periodic_tiles_heads``) instead of a fault in the fused backward."""
    if (
        dense_heads > TILES_DENSE_HEADS
    ):  # fewer heads run through the 12-head bundles by zero head padding (PeriodicTileAttn._bufs)
        raise BundleUnsupported(
            f"periodic dense tiles: {dense_heads} dense heads (validated: {TILES_DENSE_HEADS})",
            "periodic_tiles_heads",
        )
    if rows > tiles_max_rows(precision, device, head_kind):
        raise BundleUnsupported(
            f"periodic dense tiles: {rows} padded rows are past the v3 bundles' validated range (at most {tiles_max_rows(precision, device, head_kind)} rows)",
            "periodic_tiles_size",
        )
    if (
        precision == "high_precision"
        and rows > HA_SM80_HIGH_PRECISION_TILES_MAX_ROWS
        and device is not None
        and torch.device(device).type == "cuda"
        and torch.cuda.get_device_capability(torch.device(device))[0] == 8
    ):
        raise BundleUnsupported(
            f"periodic dense tiles: {rows} padded rows on sm_80 high-precision (the fp32 tiles backward serves at most {HA_SM80_HIGH_PRECISION_TILES_MAX_ROWS})",
            "periodic_tiles_size",
        )


def tiles_fwd_direct(o: Tensor, lse: Tensor, hd0: int, hd: int, device) -> bool:
    """Whether the tiles forward writes the consumer's dense-head slice ``o`` / ``lse`` (``hd0`` real heads of the bundle's ``hd``) IN PLACE: fp32
    buffers, a forward that stores through the caller's strides, and either every bundle head real (the teacher) or stores that honour a narrower
    slice (sm100: the pad heads store nothing). Otherwise the forward writes its own ``od`` / ``ld`` and one copy moves the real heads.
    """
    return (
        o.dtype == lse.dtype == torch.float32
        and _TL.fwd_writes_strided(device)
        and (int(hd0) == int(hd) or _TL.fwd_writes_pad_heads(device))
    )


def tiles_available(
    rows: int, dense_heads: int, device, head_kind: str = "gradient", precision: str | None = None
) -> str | None:
    """Why the TILES route cannot serve this call (``None``: it can): the bundles (build / forward / fused backward / tables backward) load on
    this device (fwd / bwd: kernel/sm100 | sm90 | sm80; build / tables bwd: kernel/common), at most 12 dense heads (fewer by zero head padding, or at the call's head count where a bundle runs it), the rows inside the
    validated range; ``precision`` (the class): sm80 high-precision gradient heads end at ``HA_SM80_HIGH_PRECISION_TILES_MAX_ROWS`` (16,384) rows, and the sm80 /
    sm90 default class needs its forward at the call's head count (``forward_call_heads``) to load as well."""
    try:
        check_tiles_size(
            rows, dense_heads, device, precision if head_kind == "gradient" else None, head_kind
        )
    except BundleUnsupported as exc:
        return exc.reason
    if torch.device(device).type != "cuda":
        return "tiles: no CUDA device"
    call_heads = (
        ("forward_call_heads",)
        if precision == "default" and _TL.fwd_call_heads_arch(device)
        else ()
    )  # the sm80 / sm90 default class runs the forward at the call's head count
    for which in (
        ("build", "fwd")
        + call_heads
        + (("bwd", "bwd_bf16", "tbwd") if head_kind == "gradient" else ())
    ):
        if _TL.load(which) is None:
            return f"tiles: the {which} bundle does not load here ({_TL.backend_error(which)})"
    return None


# BundleUnsupported.code: an asked TILES route where the tiles bundles do not load (sm90 / sm80: the fwd / bwd ship kernel/sm100 only)
PERIODIC_ROUTE_TILES_UNAVAILABLE = "periodic_route_tiles_unavailable"


def periodic_dense_arch_ok(arch) -> bool:
    """Whether the periodic dense release route may run on ``arch`` (``(major, minor)``). ``None`` (the torch reference / CPU) is refused: the
    route is the tiles kernels only; canonical execution serves those calls."""
    return arch is not None and tuple(int(a) for a in arch) in PERIODIC_DENSE_RELEASE_ARCHS


PD_DELTA = 0.5  # A: the smooth-cutoff taper width every periodic dense kernel is built for (tables, dense fwd / bwd, table bwd)


def _check_pd_delta() -> None:
    """Plan-time refusal: the periodic dense bundles fold the taper width 0.5 A in; a run whose taper width
    (``attn_cutoff_delta``) differs is refused, never served wrong."""
    from nvalchemi_models.models.chi._layers.attention.cutoff import attn_cutoff_delta

    d = float(attn_cutoff_delta())
    if d != PD_DELTA:
        raise BundleUnsupported(
            f"the periodic dense route is built for the taper width {PD_DELTA} A (tables, dense fwd / bwd); attn_cutoff_delta = {d}",
            "periodic_dense_delta",
        )


BAND_B_MAX = -20.0  # log2 units: every live band slot's b log2e (builder: ~[-33, -32] for m = -23; the dense kernels rely on band << core)


def band_b_bound(prm, delta: float = PD_DELTA) -> float:
    """Upper bound of every band slot's ``b log2e`` for one dense envelope ``prm = (c1, alpha, beta, m)``. A band image has d in (c1 - delta, c1), the
    envelope decreases in d, so ``b = m (1 - env(d)) <= m (1 - env(c1 - delta))`` (``m < 0``): known from the host floats, no table read."""
    c1, a1, b1, m = (float(x) for x in prm)
    x = max((c1 - delta) / c1, 1e-30)
    env = max(1.0 - x**a1, 0.0) ** b1
    return m * (1.0 - env) * 1.4426950408889634


def _check_band_weight(envelopes) -> None:
    """Plan-time refusal (always on, once per step): the dense kernels rely on band << core (``BAND_B_MAX``; README "Band-slot precondition"). The bound
    is a function of the envelope (c1, alpha, beta) and ``m = linear_bias_min_value`` only, so a config with a weaker ``m`` (or an envelope heavy at
    c1 - delta) is refused here, loudly, instead of reaching the sm_90 wide-b accuracy regime (H100 3e-4 at b -> 0; flat 5e-6 to b = -13)."""
    for li, prm in enumerate(envelopes):
        bb = band_b_bound(prm)
        if not bb < BAND_B_MAX:
            raise BundleUnsupported(
                f"the periodic dense route needs every band slot b log2e < {BAND_B_MAX}; layer {li} envelope (c1, alpha, beta, m) = "
                f"{tuple(float(x) for x in prm)} bounds it at {bb:.3g} (linear_bias_min_value too weak or the envelope too heavy at c1 - delta)",
                "periodic_band_weight",
            )


def dense_envelopes(pipe) -> list[tuple[float, float, float, float]]:
    """The per-layer dense envelope ``[c1, alpha, beta, m]`` of the pipeline's layers (``params[1]``; one host read per layer at build)."""
    return [tuple(float(x) for x in lw.params[1].detach().cpu().tolist()) for lw in pipe.layers]


# The held image-list width floor of the periodic dense step (see ``PeriodicDenseStep.prepare``).
PD_LIST_SLOTS_FLOOR = 192


def build_home_geometry(
    pos: Tensor, cell: Tensor, pbc: Tensor, sid: Tensor, head_mask: Tensor, *, list_cutoff: float, dense_cutoff: float, slots: int,
    native: bool, live_capacity: bool = True, live_margin: int = 0,
) -> PeriodicGeometry:  # fmt: skip
    """The square geometry of the periodic dense step (``periodic_dense_step`` module docstring keys): rows = columns = the ``N`` home
    atoms (``N`` a multiple of 128, ``sid = -1`` padding). The image list is the home rows' lattice list (column ids = home ids); the tile
    CSR covers rows x columns at ``dense_cutoff``."""
    n = int(pos.shape[0])
    if n % 128:
        raise ValueError(
            "build_home_geometry: n must be a multiple of 128 (pad with sid = -1 rows)"
        )
    dev = pos.device
    if native and dev.type == "cuda" and _PT._native_mode():
        return _native_square_geometry(
            pos,
            cell,
            pbc,
            sid,
            head_mask,
            list_cutoff=list_cutoff,
            slots=slots,
            live_capacity=live_capacity,
            live_margin=live_margin,
        )
    sid32 = sid.to(torch.int32)
    am = sid32 >= 0
    pos32 = pos.to(torch.float32).contiguous()
    _, _, cell_pa, inv_pa, pbc_pa = cell_geometry_reference(
        cell[None].to(torch.float32), pbc[None].to(torch.bool), sid32[None]
    )
    cell_pa, inv_pa, pbc_pa = (
        cell_pa[0].contiguous(),
        inv_pa[0].contiguous(),
        pbc_pa[0].contiguous(),
    )
    with torch.profiler.record_function("pd.lists"):
        nd, ndist, ncol, cnt, slots = image_lists_live(
            pos32, cell_pa, inv_pa, pbc_pa, am.to(torch.int32), sid32, list_cutoff, slots, 0, n, native, live_capacity,
            live_margin=live_margin,
        )  # fmt: skip
    live_slot = torch.arange(slots, device=dev)[None, :] < cnt.clamp(max=slots)[:, None]
    loc = torch.where(live_slot, ncol, torch.zeros_like(ncol)).to(torch.int32).contiguous()
    pos_l, sid_l = (
        pos32.clone(),
        sid32.clone(),
    )  # the key columns: the home atoms (own buffers, as the geometry always had)
    am_l = sid_l >= 0
    with torch.profiler.record_function("pd.tile_csr"):
        rowptr, tcols = local_rect_tile_csr(
            pos_l, am_l, sid_l, am_l.to(torch.int32), float(dense_cutoff), n, row_start=0
        )
    g = {
        "nbr_disp": nd[None], "nbr_dist": ndist[None], "nbr_col": loc[None], "pos": pos_l[None], "sid": sid_l[None],
        "col_amask": am_l.to(torch.int32)[None].contiguous(), "amask": am[None].contiguous(),
        "head_mask": head_mask.to(torch.float32)[None].contiguous(), "tile_rowptr": rowptr, "tile_cols": tcols,
    }  # fmt: skip
    return PeriodicGeometry(g=g, nbr_cnt=cnt)


_SQ_CSR: dict = {}  # (n, device) -> the square layout's empty tile CSR (read-only; the tables / tiles reach call is list-only)


def glue_layout(pos: Tensor, cell: Tensor, pbc: Tensor, sid: Tensor) -> SimpleNamespace:
    """The per-atom geometry layout of ONE periodic sample in ONE ``periodic_tables_glue.prep`` launch (no wrap: ``pos`` is the step's wrapped
    position): ``pos (1, N, 3)``, ``cell`` / ``inv (1, N, 3, 3)`` (the inverse as adjugate / determinant in fp64, rounded once), ``pbc (1, N, 3)``
    fp32 0 / 1, ``amask`` / ``sid (1, N)`` int32 -- the layout the captured native bodies build every replay (``CapturedTableStep._body_native``),
    so the eager / first-call step reads the same geometry. A kernel-mode CUDA call whose glue did not load is the typed
    ``periodic_dense_kernel_unavailable``."""
    n, dev, f32, i32 = int(pos.shape[0]), pos.device, torch.float32, torch.int32
    arch = _PT.table_arch(dev, True)
    glue = _PT.load_glue_backend(arch)
    if glue is None:
        _PT.note_missing_kernel("glue", "periodic_dense.glue_layout", arch)  # raises (typed)
    t = SimpleNamespace(
        pos=torch.empty(1, n, 3, dtype=f32, device=dev), cell=torch.empty(1, n, 3, 3, dtype=f32, device=dev),
        inv=torch.empty(1, n, 3, 3, dtype=f32, device=dev), pbc=torch.empty(1, n, 3, dtype=f32, device=dev),
        amask=torch.empty(1, n, dtype=i32, device=dev), sid=torch.empty(1, n, dtype=i32, device=dev),
    )  # fmt: skip
    glue.prep(pos.to(f32).contiguous(), cell.to(f32).contiguous(), pbc.to(torch.bool).contiguous().view(torch.uint8), sid.to(i32).contiguous(),
              t.pos, t.cell, t.inv, t.pbc, t.amask, t.sid)  # fmt: skip
    return t


def _native_square_geometry(
    pos: Tensor, cell: Tensor, pbc: Tensor, sid: Tensor, head_mask: Tensor, *, list_cutoff: float, slots: int, live_capacity: bool, live_margin: int
) -> PeriodicGeometry:  # fmt: skip
    """:func:`build_home_geometry` (the tables / tiles routes: home columns only) on a kernel-mode CUDA call, the
    captured native body's geometry eagerly: the glue prep (:func:`glue_layout`) in place of ``cell_geometry_reference`` and its
    casts, the installed image-list builder on its outputs (its dead slots already hold column 0: no masking), the glue layout's pos / sid /
    amask as the columns (no copies, no dead tail: no concatenation), and the capture's empty tile CSR (the reach call of these routes is
    list-only, ``PeriodicTileAttn._list_ops``)."""
    n, dev = int(pos.shape[0]), pos.device
    t = glue_layout(pos, cell, pbc, sid)
    with torch.profiler.record_function("pd.lists"):
        nd, ndist, ncol, cnt, slots = image_lists_live(
            t.pos[0], t.cell[0], t.inv[0], t.pbc[0], t.amask[0], t.sid[0], list_cutoff, slots, 0, n, True, live_capacity,
            live_margin=live_margin,
        )  # fmt: skip
    csr = _SQ_CSR.get((n, str(dev)))
    if csr is None:
        csr = _SQ_CSR[(n, str(dev))] = (
            torch.zeros(1, -(-n // 128) + 1, dtype=torch.int32, device=dev),
            torch.full((1, 1), -1, dtype=torch.int32, device=dev),
        )
    g = {
        "nbr_disp": nd[None], "nbr_dist": ndist[None], "nbr_col": ncol[None], "pos": t.pos, "sid": t.sid, "col_amask": t.amask,
        "amask": t.sid >= 0, "head_mask": head_mask.to(torch.float32)[None].contiguous(), "tile_rowptr": csr[0], "tile_cols": csr[1],
    }  # fmt: skip
    return PeriodicGeometry(g=g, nbr_cnt=cnt)


class PeriodicStepDropped(RuntimeError):
    """A periodic attention called after its :class:`PeriodicDenseStep` was freed (``code = "periodic_step_dropped"``)."""

    code = "periodic_step_dropped"


def _cap_bucket(x: int) -> int:
    """Round a table capacity up to the next 2^k or 1.5 * 2^k: envelopes of similar size share one capacity (one forward state per distinct (CAPT, CAPE))."""
    x = max(int(x), 1)
    k = 1 << (x - 1).bit_length()
    return k if x > (3 * k) // 4 else (3 * k) // 4


def _steady_tile_caps(need_t: int, need_e: int, full_t: int, n: int) -> tuple[int, int]:
    """The held (CAPT, CAPE) after the first call's counts: bucketed with headroom, CAPT clamped to the dense bound and to the int32 tile
    indexing (past ~45k rows the bucket of 1.15 x the kept count passes INT32_TILES while the count itself fits); CAPE >= 24 N + 1: the
    forward's sparse path (N <= 4096 only) is entered only at or below that."""
    return (
        min(full_t, _TL.INT32_TILES, _cap_bucket(int(1.15 * need_t) + 8)),
        max(_cap_bucket(int(1.25 * need_e) + 4096), 24 * n + 1024),
    )


def _rows4(dst: Tensor, src: Tensor) -> None:
    """``dst.copy_(src)`` for ``(P, N, H, DH)`` head slices (o / do layouts): the strided_copy row kernel on their ``(P, H, N, DH)`` views."""
    _SC.rows_(dst.permute(0, 2, 1, 3), src.permute(0, 2, 1, 3))


class PeriodicTileAttn:
    """The tiles route's attention (contract v3): the list heads on the installed reach with the dense group off, the dense heads on the
    tile-sparse forward / fused backward bundles (:mod:`periodic_tiles`) over the layer's :class:`~periodic_tiles.TileTables`; the table
    cotangents go through :func:`periodic_tiles.tables_bwd` (the ``periodic_tiles_build_bwd`` bundle) to ``dpos`` and the virial."""

    def __init__(self, base, step) -> None:
        # the step owns this attention (step -> bundle -> sessions -> plan -> runtime -> attn): a WEAK back reference, so a dropped step is
        # freed by reference counting, not by the cyclic GC
        self.base, self.step = base, step
        self.native, self.is_high_precision, self.acc_in_kernel = (
            base.native,
            base.is_high_precision,
            base.acc_in_kernel,
        )
        self.name = base.name + "+periodic-tiles"
        self._zero_rowptr: dict = {}  # (shape, dtype, device) -> the persistent zero tile rowptr of the dense-off reach call

    @property
    def step(self):
        s = self._step()
        if s is None:
            raise PeriodicStepDropped(
                "the periodic dense step of this attention was freed: build a new step (re-plan) to evaluate"
            )
        return s

    @step.setter
    def step(self, step) -> None:
        try:
            self._step = weakref.ref(step)
        except TypeError:  # an object without weak references (a test's stand-in namespace) owns no attention: held strongly
            self._step = lambda: step

    def hoist_prep_ok(
        self, rows: int, cols: int
    ) -> bool:  # the hoisted prep reads the full CSR: not with the split
        return False

    def __getattr__(self, name):
        return getattr(self.__dict__["base"], name)

    def _list_ops(self, a):
        from dataclasses import replace

        g = dict(a.g)
        rp = g["tile_rowptr"]
        key = (tuple(rp.shape), rp.dtype, rp.device)
        zero = self._zero_rowptr.get(key)
        if (
            zero is None
        ):  # the dense group off in the reach call: no column tile is listed (ONE persistent zero table, read-only)
            zero = self._zero_rowptr[key] = torch.zeros_like(rp)
        g["tile_rowptr"] = zero
        # and ONE persistent empty column table of width 1 (-1, read-only) in place of the step's dense CSR: the reach entry picks its
        # gate schedule from tile_cols' WIDTH (list_fwd_general._varhead_entry: tw <= 4 = the list-only schedule), so the eager step (its dense CSR,
        # e.g. 64 wide) and the captured body (its own (P, 1) stub) took different schedules for the same list-only call and differed in
        # the fp32 accumulation
        tc = g["tile_cols"]
        ckey = ("cols", int(tc.shape[0]), tc.dtype, tc.device)
        stub = self._zero_rowptr.get(ckey)
        if stub is None:
            stub = self._zero_rowptr[ckey] = torch.full(
                (int(tc.shape[0]), 1), -1, dtype=tc.dtype, device=tc.device
            )
        g["tile_cols"] = stub
        return replace(a, g=g)

    def _tile(self, a):
        li = self.step._layer_of(a.params)
        return li, self.step._tiles[self.step.envelopes[li]]

    def _bf16_bwd(self, device) -> bool:
        """Whether the backward runs the default-class bf16 bundle (``bwd_bf16``: bf16 contiguous operands / destinations); else the fp32 bundle."""
        return not self.is_high_precision

    def _fwd_at_call_heads(self, device) -> bool:
        """Whether the dense forward runs the sm80 / sm90 default-class kernel at the call's head count (:func:`periodic_tiles.fwd_call_heads`: the consumer's
        bf16 real-head views in, o32 / o / lse written in place; every head count): the default class on sm80 / sm90. Else the 12-head fp32 forward
        (sm100: the forward at the call's head count)."""
        return not self.is_high_precision and _TL.fwd_call_heads_arch(device)

    def _bufs(self, a, hl) -> SimpleNamespace:
        """The session's dense-tile buffers of one shape, allocated ONCE (``step._tile_buf``, shared with the captures like ``_tile_fwd``).
        ZERO HEAD PADDING to the bundles' 12 dense heads (students: 4 / 8) where a bundle runs 12 (the sm100 forward, the sm80 / sm90 default-class
        forward and the sm80 / sm100 fp32 backward run the call's head count: ``fwd_views`` / ``bwd_views``): the extra heads of q / k / v / o / do / lse are zeroed at
        allocation and never written (every call fills the real-head slice in place), so do = 0 gives them dP = dS = 0: nothing reaches
        the real heads or the head-summed table cotangents. Exact; at 12 heads there is no padding. The kernel outputs (od / ld, dq / dk /
        dv) are written whole by the bundles every call. The layers share one set: every call refills its operands."""
        p_, h, n, dh = (int(x) for x in a.q.shape)
        hd0, dev = h - int(hl), a.q.device
        key = (n, p_, hd0, dh, str(dev))
        bf = self.step._tile_buf.get(key)
        if bf is None:
            f32, bf16, hd = torch.float32, torch.bfloat16, max(hd0, TILES_DENSE_HEADS)

            def z(*sh, dt=f32):
                return torch.zeros(*sh, dtype=dt, device=dev)

            # q / k / v and dq / dk / dv are ONE (3, 1, P, hd, N, DH) allocation each (the glue moves the triple in one launch). The default-class
            # class: fp32 forward operands; where the backward runs the bf16 bundle, bf16 backward operands / outputs (its dtypes) and do in bf16.
            is_high_precision, bb = self.is_high_precision, self._bf16_bwd(dev)
            views = (
                is_high_precision and hd0 == hd
            )  # the fp32 class at 12 dense heads passes the consumer's views both ways: no operand / output buffers
            # the backward passes the consumer's views as well where the default-class bundle takes them (periodic_tiles.bwd_bf16 converts /
            # pads them, default_views on the strided_copy row kernel): no backward buffers
            # and the high-precision class on sm80 / sm100 at the students' 4 / 8 heads: the fp32 backward runs the call's head count on the
            # consumer's views (periodic_tiles.bwd_takes_call_heads); the forward pads except on sm100 (fcall below) and the sm80 / sm90 default class (fch)
            bv = (
                views
                or (bb and _TL.bwd_bf16_takes_views())
                or (
                    is_high_precision
                    and not bb
                    and hd0 in _TL.BWD_CALL_HEADS
                    and _TL.bwd_takes_call_heads(dev)
                )
            )
            # the sm100 forward runs the call's head count (periodic_tiles.fwd_takes_call_heads): hf = hd0 forward heads, so the high-precision
            # class passes the consumer's views (no operand buffer, no copy) and the default class rounds its operands to bf16 into an
            # hd0-head buffer (the one copy the class needs); fp32 o32 / lse are written in place (od / ld: the copy route of a non-fp32
            # destination, at the forward's heads)
            fcall = hd0 in _TL.FWD_CALL_HEADS and _TL.fwd_takes_call_heads(dev)
            hf = hd0 if fcall else hd
            fv = views or (
                fcall and is_high_precision
            )  # the forward takes the consumer's q / k / v views
            # q / k / v buffer: the forward's operands (hf heads) unless it takes views, else the 12-head fp32 backward's (hd heads) unless that
            # takes views or runs the bf16 bundle (its own qkv16_all); fcall and the 12-head fp32 backward never need it together (fcall -> fv in that class)
            # the sm80 / sm90 default-class forward at the call's head count reads the consumer's views and writes its slices: no forward operands / outputs
            fch = self._fwd_at_call_heads(dev)
            qh = 0 if fch else hf if not fv else hd if not (bv or bb) else 0
            qkv_all = z(3, 1, p_, qh, n, dh) if qh else None
            bf = self.step._tile_buf[key] = SimpleNamespace(
                hd0=hd0, hd=hd, hf=hf, views=views, fwd_views=fv, bwd_views=bv, qkv_all=qkv_all, qkv=None if qkv_all is None else tuple(qkv_all),
                od=None if fch else z(1, p_, n, hf, dh), ld=None if fch else z(1, p_, hf, n), o=None if bv else z(1, p_, n, hd, dh), lse=None if bv else z(1, p_, hd, n),
                do=None if bv else z(1, p_, n, hd, dh, dt=bf16 if bb else f32),
                dqkv_all=None if bv else z(3, 1, p_, hd, n, dh, dt=bf16 if bb else f32),
                qkv16_all=z(3, 1, p_, hd, n, dh, dt=bf16) if bb and not bv else None,
            )  # fmt: skip
            bf.dqkv = None if bv else tuple(bf.dqkv_all)
            bf.qkv16 = tuple(bf.qkv16_all) if bf.qkv16_all is not None else None
            bf.do_os = None  # the default-class 12-head path's bf16 do on o's strides (allocated on first use: the first call of a structure is eager)
        return bf

    def _operands(self, a, hl, bf, views):
        """q / k / v of the dense heads as the bundles' ``(1, P, H, N, DH)`` fp32 operands (H = 12, or the real hd0 where the bundle runs the
        call's head count): the default class rounds them to bf16 (the class's dense operands) on the way into the head slice of the session
        buffers; ``views`` (the high-precision class at 12 dense heads, or at the forward's call head count: ``bf.fwd_views``) passes the
        strided views (the bundles' contract takes them)."""
        src = (a.q[:, hl:], a.k[:, hl:], a.v[:, hl:])
        if views:
            return tuple(t.unsqueeze(0) for t in src)
        _SC.put3(
            bf.qkv_all[:, 0, :, : bf.hd0], src, None if self.is_high_precision else torch.bfloat16
        )
        return bf.qkv

    def fwd(
        self,
        a,
        hm,
        o,
        o32,
        dmom,
        lse,
        gen_code,
        will_backward=False,
        prep_key=None,
        dense_dead=False,
    ) -> None:
        from nvalchemi_models.models.chi._backends.cute.attention.list_attention import (
            dense_heads_off,
        )
        from nvalchemi_models.models.chi._backends.cute.attention.stage import _pretailed_params

        step = self.step
        hl = step.pipe.spec.group_heads[0]
        with dense_heads_off(), torch.profiler.record_function("pd.list_fwd"):
            self.base.fwd(self._list_ops(a), hm, o, o32, dmom, lse, gen_code, will_backward)
        if self._fwd_at_call_heads(a.q.device):
            with torch.no_grad(), torch.profiler.record_function("pd.dense_fwd_tiles"):
                self._fwd_call_heads(a, hl, o, o32, lse)
            return
        with torch.no_grad(), torch.profiler.record_function("pd.dense_fwd_tiles"):
            li, tab = self._tile(a)
            bf = self._bufs(a, hl)
            q5, k5, v5 = self._operands(a, hl, bf, bf.fwd_views)
            p_, hd, n, dh = q5.shape[1:]  # hd: the forward's heads (bf.hf: 12, or hd0 on sm100)
            hd0 = bf.hd0
            tail = _pretailed_params(a.params)
            if tail.numel() != 16:
                raise RuntimeError(
                    "periodic_dense_attention_forward: the tailed params table was not built before the capture (warm eagerly first)"
                )
            prm = tail.as_strided((1, 2, 4), (16, 4, 1))
            # H / A: the forwards route on the layer's dense c1 at setup, so their state is per layer; sm100's setup is params-free and its state
            # (workspaces as large as the tables at 16k) stays ONE per shape. The setup reads the HOST envelope row (``step.envelopes[li]``,
            # read once at build; the same row the tables / tiles are keyed on), so it runs no device reduction and no D2H sync
            ha = torch.cuda.get_device_capability(a.q.device)[0] < 10
            env = tuple(step.envelopes[li]) if ha else None
            key = (
                int(n),
                tab.cap_t,
                tab.cap_e,
                str(a.q.device),
                int(hd),
                tail.data_ptr() if ha else None,
                env,
            )
            st = step._tile_fwd.get(key)
            if st is None:
                prm_host = (
                    torch.tensor([[0.0, 0.0, 0.0, 0.0], list(env)], dtype=torch.float32).reshape(
                        1, 2, 4
                    )
                    if ha
                    else None
                )
                st = step._tile_fwd[key] = _TL.fwd_setup(
                    int(n), tab.cap_t, tab.cap_e, a.q.device, hd=int(hd), params=prm_host
                )
            tl = step._tl
            # The dense-head mask is unit on every served call (``dense_mask_unit``, checked at construction: every dataset's dense heads all live; a dead
            # dataset is refused), so the head-mask product is the identity. On a forward that writes through the caller's strides the kernel writes the
            # consumer's head slices in place: no mask product, no copy. The teacher (12 dense heads) does so on every arch; a student's slice (``hd0`` = 4 / 8
            # real heads) on sm100, where the forward runs the call's head count (``fwd_takes_call_heads``: no pad heads; ``fwd_writes_pad_heads`` covers a padded call);
            # the H / A student forwards write their own ``od`` / ``ld`` and one copy moves the real heads.
            oo, ll = o32[:, :, hl:], lse[:, hl:]
            direct = tiles_fwd_direct(oo, ll, hd0, hd, a.q.device)
            od, ld = (oo.unsqueeze(0), ll.unsqueeze(0)) if direct else (bf.od, bf.ld)
            _TL.fwd(q5, k5, v5, prm, tab, float(a.scale), PD_DELTA, st, od, ld, tl.amask, tl.sid)
            _route(
                "dense_fwd",
                f"tiles: v3 forward ({_TL.loaded_file('fwd')}), tables {_TL.loaded_file('build')}",
            )
            _route("dense_fwd_heads", f"{int(hd)} forward heads ({hd0} real)")
            _route(
                "dense_fwd_out",
                "in place (the kernel writes the consumer's head slices)"
                if direct
                else "copy (the kernel's own buffers)",
            )
            if not direct:
                _rows4(oo, od[0, :, :, :hd0])  # the real heads (a no-op slice at 12)
                _SC.copy_(ll, ld[0, :, :hd0])
            if o is not None:
                _rows4(o[:, :, hl:], oo)

    def _fwd_call_heads(self, a, hl, o, o32, lse) -> None:
        """The sm80 / sm90 default-class dense forward: the consumer's bf16 q / k / v dense-head views (the real head count, no upcast / padding) into its
        o32 / o / lse dense-head slices in place, over the layer's tables. The per-shape state (split plan + workspaces) is made on the first
        (eager) call of a shape and shared by the layers and the captures (``step._tile_fwd``), like the sm100 forward's."""
        # the default-class layer always passes its bf16 o; the kernel writes o32 and o together
        if o is None:
            raise RuntimeError(
                "periodic tiles forward at the call's head count: the default-class forward needs the consumer's bf16 o"
            )
        step = self.step
        _, tab = self._tile(a)
        dev = a.q.device
        n, hd0 = int(a.q.shape[2]), int(a.q.shape[1]) - int(hl)
        key = ("call_heads", n, tab.cap_t, tab.cap_e, str(dev), hd0)
        st = step._tile_fwd.get(key)
        if st is None:
            st = step._tile_fwd[key] = _TL.fwd_call_heads_setup(
                n, tab.cap_t, tab.cap_e, dev, hd=hd0
            )
        q5, k5, v5 = (t[:, hl:].unsqueeze(0) for t in (a.q, a.k, a.v))
        o32_5, o_5, l5 = (
            o32[:, :, hl:].unsqueeze(0),
            o[:, :, hl:].unsqueeze(0),
            lse[:, hl:].unsqueeze(0),
        )
        tl = step._tl
        _TL.fwd_call_heads(q5, k5, v5, tab, float(a.scale), st, o32_5, o_5, l5, tl.amask, tl.sid)
        _route(
            "dense_fwd",
            f"tiles: forward at the call's head count ({_TL.loaded_file('forward_call_heads')}), tables {_TL.loaded_file('build')}",
        )
        _route(
            "dense_fwd_out", "in place (the kernel writes the consumer's head slices: o32, o, lse)"
        )

    def bwd(
        self,
        a,
        hm,
        o32,
        lse,
        go,
        ddmom,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        dparams,
        d_nbr_disp,
        dpos,
        d_nbr_disp_acc=None,
        dpos_acc=None,
    ) -> None:
        from nvalchemi_models.models.chi._backends.cute.attention.stage import _pretailed_params

        step = self.step
        hl = step.pipe.spec.group_heads[0]
        with torch.profiler.record_function("pd.list_bwd"):
            self.base.bwd(
                self._list_ops(a),
                hm,
                o32,
                lse,
                go,
                ddmom,
                dq,
                dk,
                dv,
                dgq,
                dgk,
                dparams,
                d_nbr_disp,
                dpos,
                d_nbr_disp_acc,
                dpos_acc,
            )
        li, tab = self._tile(a)
        bf = self._bufs(a, hl)
        hd0 = bf.hd0
        tail = _pretailed_params(a.params)
        prm = tail.as_strided((1, 2, 4), (16, 4, 1))
        tl = step._tl
        with torch.no_grad(), torch.profiler.record_function("pd.dense_bwd_tiles"):
            src = (a.q[:, hl:], a.k[:, hl:], a.v[:, hl:])
            if bf.bwd_views:
                # the fp32 class at 12 dense heads (any head count on sm80 / sm100: bwd_takes_call_heads), and the default-class bundle where it takes views (any head count: it converts / pads
                # them itself): every operand and destination as the consumer's strided view (q / k / v / o / do / lse by their strides,
                # dq / dk / dv written in place into the head slices): no torch copy either way
                if not (o32.dtype == lse.dtype == torch.float32) or (
                    bf.views and not (dq.dtype == dk.dtype == dv.dtype == torch.float32)
                ):
                    raise RuntimeError(
                        "periodic tiles bwd: the in-place view path needs fp32 o32 / lse (and fp32 dq / dk / dv in the fp32 class)"
                    )
                q5, k5, v5 = (t.unsqueeze(0) for t in src)
                o5, l5 = o32[:, :, hl:].unsqueeze(0), lse[:, hl:].unsqueeze(0)
                do5 = (
                    go[:, :, hl:]
                    if go.dtype == torch.float32 or not self.is_high_precision
                    else go[:, :, hl:].float()
                ).unsqueeze(0)
                dq5, dk5, dv5 = (t[:, hl:].unsqueeze(0) for t in (dq, dk, dv))
            else:
                # padded heads (the bundle runs 12; students 4 / 8) or the default-class bf16 operands (the bundle takes contiguous bf16 q / k / v):
                # the real-head slices are copied into the session buffers, the q / k / v triple in one launch. The default-class bwd bundle's
                # operands (q / k / v / do) are bf16 and its dq / dk / dv bf16: written to the session buffers, cast into the consumer's once.
                bb = self._bf16_bwd(a.q.device)
                if bb:
                    _SC.put3(bf.qkv16_all[:, 0, :, :hd0], src)
                    q5, k5, v5 = bf.qkv16
                else:
                    q5, k5, v5 = self._operands(a, hl, bf, bf.views)
                o5, l5, do5, (dq5, dk5, dv5) = bf.o, bf.lse, bf.do, bf.dqkv
                if bb and hd0 == bf.hd:
                    # 12 dense heads (no head padding): the bf16 bundle reads o32 / lse by their strides, so it takes the consumer's views (no
                    # copies; laid out on o's strides
                    # (the sm100 entry requires do.stride() == o.stride()).
                    o5, l5 = o32[:, :, hl:].unsqueeze(0), lse[:, hl:].unsqueeze(0)
                    do5 = bf.do_os
                    if do5 is None or do5.shape != o5.shape or do5.stride() != o5.stride():
                        do5 = bf.do_os = torch.empty_strided(
                            o5.shape, o5.stride(), dtype=torch.bfloat16, device=o5.device
                        )
                    _rows4(do5[0], go[:, :, hl:])
                else:
                    _rows4(o5[0, :, :, :hd0], o32[:, :, hl:])
                    _SC.copy_(l5[0, :, :hd0], lse[:, hl:])
                    _rows4(do5[0, :, :, :hd0], go[:, :, hl:])
            # the table cotangents (written whole by the dense backward, read by this layer's tables backward): the package workspaces
            # (periodic_tables._ws, freed by bundle_state.release_all), not a fresh allocation per layer call
            dlb = _PT._ws("tiles_dlb", None, (1, tab.cap_t, _TL.RT, _TL.CT), a.q.device)
            dent_t = _PT._ws("tiles_dent_t", None, (1, tab.cap_e), a.q.device)
            dent_b = _PT._ws("tiles_dent_b", None, (1, tab.cap_e), a.q.device)
            (_TL.bwd_bf16 if self._bf16_bwd(a.q.device) else _TL.bwd)(
                q5,
                k5,
                v5,
                o5,
                l5,
                do5,
                prm,
                tab,
                float(a.scale),
                PD_DELTA,
                dq5,
                dk5,
                dv5,
                dlb,
                dent_t,
                dent_b,
                tl.amask,
                tl.sid,
            )
            if not bf.bwd_views:
                _SC.get3((dq[:, hl:], dk[:, hl:], dv[:, hl:]), bf.dqkv_all[:, 0, :, :hd0])
            ROUTE_LOG["dense_bwd_tiles_calls"] = int(ROUTE_LOG.get("dense_bwd_tiles_calls", 0)) + 1
            _route(
                "dense_bwd",
                f"tiles: v3 fused dense backward ({_TL.loaded_file('bwd_bf16' if self._bf16_bwd(a.q.device) else 'bwd')}) calls={ROUTE_LOG['dense_bwd_tiles_calls']}; "
                f"tables backward ({_TL.loaded_file('tbwd')})",
            )
            prm_t = step._tile_prm[step.envelopes[li]]
            nt = int(tl.pos.shape[1])
            if not (dpos.is_contiguous() and dpos.dtype == torch.float32):
                # the bundle accumulates into the step's fp32 contiguous dpos rows; any other layout would need a torch zero + add per layer
                raise BundleUnsupported(
                    f"periodic tiles bwd: dpos must be fp32 contiguous (got {dpos.dtype}, strides {tuple(dpos.stride())}); "
                    "no torch accumulate inside a native step",
                    PERIODIC_TILES_DPOS_LAYOUT,
                )
            acc = dpos.view(-1)[: 3 * nt].view(1, nt, 3)
            # the layer's cell cotangent goes into its slot of the step's per-layer stack; the virial takes cell^T (sum over layers) ONCE per
            # step
            tc_slot = step._tile_tc_slot(li, a.q.device) if step._virial is not None else None
            tp, tc = _TL.tables_bwd(
                tl.pos,
                tl.cell,
                tl.inv,
                tl.pbc,
                tl.amask,
                tl.sid,
                prm_t,
                PD_DELTA,
                tab,
                dlb,
                dent_t,
                dent_b,
                dpos=acc,
                dcell=tc_slot,
            )  # the bundle accumulates into the step's dpos rows in place (no zeroed output, no add)


# ============================================================================================ the step
pd_list_cutoff = list_cutoff_eff  # the list cutoff of the periodic dense step (``periodic_dense_step.list_cutoff_eff``)


class PeriodicDenseStep(ExternalGeometryStep):
    """The release step of ONE periodic system with live dense heads, exact image sum (module docstring). ``run`` (direct heads)
    / ``run_grad`` (gradient heads) take ``(pos, cell, pbc, z, dataset_id, charge, spin, *, sid)``; ``n`` may be any
    count (padded to 128 internally with ``sid = -1`` rows; forces come back for the ``n`` input rows).

    ``route``: ``tiles`` (the only route; the release resolves it with :func:`resolve_periodic_route`). CUDA only (the tiles bundles); a CPU /
    reference-mode pipeline is refused at construction (``periodic_dense_arch``: canonical execution serves it). The layer stack runs eagerly; :meth:`capture`
    records the model part for a fixed geometry."""

    def __init__(
        self,
        pipe,
        *,
        slots: int = 256,
        route: str | None = None,
        reason: str | None = None,
        **kw,
    ) -> None:
        if not periodic_dense_arch_ok(pipe.arch):
            raise BundleUnsupported(
                f"the periodic dense release route is gated on {sorted(PERIODIC_DENSE_RELEASE_ARCHS)} only (this pipeline: {pipe.arch})",
                "periodic_dense_arch",
            )
        _check_pd_delta()
        kw.setdefault(
            "grad_save", "auto"
        )  # full saved state where it fits the workspace budget, else recompute (one call, no row chunks)
        super().__init__(pipe, slots=slots, **kw)
        # the TILES route is the only one
        self.route = str(route or "tiles")
        if self.route != "tiles":
            raise ValueError(f"PeriodicDenseStep: route must be 'tiles', got {self.route!r}")
        self.route_reason = reason or f"{self.route} (asked)"
        ROUTE_LOG["route"] = f"{pipe.precision.value}: {self.route_reason}"
        self._params_layer = {int(lw.params.data_ptr()): i for i, lw in enumerate(pipe.layers)}
        self._tiles: dict = {}  # tiles route: envelope -> TileTables (static capacities, rebuilt in place every call)
        self._tile_caps: dict = {}  # tiles route: atom rows -> {envelope: (CAPT, CAPE)}
        self._tile_prm: dict = {}  # tiles route: envelope -> its (4,) device tensor
        self._tile_fwd: dict = {}  # tiles route: (rows, CAPT, CAPE, device, HD) -> the forward bundle's per-shape state
        self._tile_buf: dict = {}  # tiles route: (rows, P, dense heads, DH, device) -> the dense operand / output buffers (PeriodicTileAttn._bufs)
        self._tl: SimpleNamespace | None = (
            None  # tiles route: the step's per-atom geometry inputs of the build
        )
        self.tile_counts: dict = {}  # tiles route: envelope -> (nnz, n_ent) of the last call
        self._virial: Tensor | None = None
        self._tile_tc: Tensor | None = (
            None  # tiles route: (layers, 1, 3, 3) per-layer cell cotangents, summed into the virial once per step
        )
        self._tile_tc_dirty = (
            False  # a tiles backward wrote a slot since the last _flush_tile_virial
        )
        self._call_route = self.route
        # the dense heads' mask is a per-DATASET table row (``dataset_head_mask``, broadcast over the rows): decided ONCE here (one host read
        # at construction), never per call. True when every dataset's dense-head row is all 0 (the dense group dead: this route refuses it)
        # or all 1 -- the head-mask product after the dense kernel is then the identity (the kernel zeroes the padded rows itself)
        hl0 = pipe.spec.group_heads[0]
        dmask = pipe.embedding_w["dataset_head_mask"][:, hl0:].detach().float().cpu()
        self.dense_mask_unit = bool(((dmask == 0).all(1) | (dmask == 1).all(1)).all())
        if not self.dense_mask_unit:
            raise BundleUnsupported(
                "PeriodicDenseStep: the tiles route needs a unit dense-head mask (every dataset's dense heads all live or all dead: one dense head "
                "group); this model's mask mixes live and dead dense heads in one dataset",
                PERIODIC_TILES_MASK_NOT_UNIT,
            )
        self._slots_cap: int | None = (
            None  # the held list width (stable session shapes; see ``prepare``)
        )
        self.envelopes = dense_envelopes(pipe)
        _check_band_weight(self.envelopes)
        _route(
            "dense",
            "tiles: list heads on the installed reach (dense group off) + the tile-sparse dense forward / fused backward bundles",
        )

    def _layer_of(self, params: Tensor) -> int:
        return self._params_layer[int(params.data_ptr())]

    def _session(self, role: str, **kw):
        sess = super()._session(role, **kw)
        for pl in (getattr(sess, "fwd_plan", None), getattr(sess, "bwd_plan", None)):
            rt = getattr(pl, "runtime", None)
            if rt is not None and not isinstance(rt.attn, PeriodicTileAttn):
                rt.attn = PeriodicTileAttn(rt.attn, self)
        return sess

    def _long_range_shortcut(self, pbc: Tensor) -> bool:
        """The wide embedding group as list math over the LATTICE list: exact for a periodic cell too (the list holds every image
        inside the list cutoff), when every wide clamped cutoff is strictly inside it."""
        cuts = _long_range_cutoffs(self.pipe.embedding_w)
        lc = pd_list_cutoff(self.pipe)
        return bool(cuts) and all(math.isfinite(c) and c < lc for c in cuts)

    def _embedding_options(self) -> dict:
        opts = super()._embedding_options()
        opts["list_cutoff"] = pd_list_cutoff(
            self.pipe
        )  # the embedding kernels' list cutoff = the list's own
        return opts

    def _grad_embedding_options(self, dataset_id: Tensor) -> dict:
        opts = super()._grad_embedding_options(dataset_id)
        if opts.get("long_range_via_list") and not self._long_range_shortcut(
            torch.ones(3, dtype=torch.bool)
        ):
            raise NotImplementedError(
                f"PeriodicDenseStep: the wide embedding group's clamped cutoffs {_long_range_cutoffs(self.pipe.embedding_w)} A are not all inside the list "
                f"cutoff {pd_list_cutoff(self.pipe)} A (a non-finite wide cutoff has no release route)"
            )
        if opts.get("long_range_via_list"):
            alt = self._fused_embedding_long_range_from_list(opts)
            if alt is not None:
                return alt
        return opts

    def _fused_embedding_long_range_from_list(self, opts: dict) -> dict | None:
        """The wide group inside the FUSED FUSED_EMBEDDING rows (``fused_embedding_long_range_from_list``: groups past 0 summed over the same image list -- exact here,
        every wide clamped cutoff is inside the list cutoff) instead of the unfused ``long_range_via_list`` shortcut. Admitted where the FUSED_EMBEDDING rows
        accept the call at plan time (forward AND backward plan: Blackwell, the gated D / slots / rows, the backward's P = 1, M > 16);
        a refusal (``ValueError``) on a native CUDA pipeline is the typed ``BundleUnsupported(code="fused_embedding_long_range_from_list")``; only a reference
        pipeline (``arch`` None) keeps the shortcut, logged once and named in ``fused_embedding_long_range_route``. Decided once per (rows, width, options)."""
        from nvalchemi_models.models.chi._backends.cute.embedding.stage import (
            embedding_bwd_plan,
            embedding_fwd_plan,
        )

        rows = int(getattr(self, "_pd_rows", 0) or 0)
        if rows <= 0:
            return None
        key = (rows, int(self.slots_eff), repr(sorted(opts.items())))
        cache = self.__dict__.setdefault("_e2wl", {})
        if key not in cache:
            alt = {k: v for k, v in opts.items() if k != "long_range_via_list"} | {
                "fused_embedding": True,
                "fused_embedding_long_range_from_list": True,
            }
            pipe = self.pipe
            try:
                embedding_fwd_plan(pipe.spec, pipe.precision, pipe.arch, rows=rows, packs=1, samples=1, slots=self.slots_eff, want_saved=True,
                                   device=pipe.device, **alt)  # fmt: skip
                embedding_bwd_plan(pipe.spec, pipe.precision, pipe.arch, rows=rows, packs=1, samples=1, slots=self.slots_eff, n_cols=0,
                                   device=pipe.device, **alt)  # fmt: skip
                cache[key] = (alt, "engaged")
            except ValueError as exc:
                if pipe.arch is not None and torch.device(pipe.device).type == "cuda":
                    # the shortcut is a torch path (reference norm / readout math): a native release step never falls back to it
                    raise BundleUnsupported(
                        f"the FUSED_EMBEDDING rows refused long_range_from_list ({str(exc)[:300]}); no long_range_via_list torch shortcut inside a native step",
                        FUSED_EMBEDDING_LONG_RANGE_FROM_LIST,
                    ) from exc
                # a reference pipeline: the shortcut IS its reference
                cache[key] = (None, f"refused: {str(exc)[:200]}")
                _log.warning(
                    "periodic dense: FUSED_EMBEDDING long_range_from_list refused (%s): the long_range_via_list shortcut serves",
                    exc,
                )
        alt, why = cache[key]
        self.fused_embedding_long_range_route = f"long_range_from_list {why}"
        _route("embedding_wide", self.fused_embedding_long_range_route)
        return alt

    def _tiles_prepare(self, pos: Tensor, cell: Tensor, pbc: Tensor, sid: Tensor, n: int) -> None:
        """The tiles route's table stage (contract v3, ``_kernels/<arch>/periodic_pair_tiles_build``): one build per distinct dense envelope into static-capacity
        destination tensors. Capacities start at the dense bound (small systems) or a fraction of it, are re-sized to the first call's counts
        (+ headroom) and grow on an overflow flag (one host read of every layer's counts per call, in this eager stage)."""
        dev = pos.device
        f32 = torch.float32
        cellf = cell.float()
        self._tcell = cellf
        if (
            dev.type == "cuda" and _PT._native_mode()
        ):  # the captured native body's layout in ONE glue launch
            self._tl = glue_layout(pos, cellf, pbc, sid)
        else:
            self._tl = SimpleNamespace(
                pos=pos.float().reshape(1, n, 3).contiguous(),
                cell=cellf.reshape(1, 1, 3, 3).expand(1, n, 3, 3).contiguous(),
                inv=_inv3(cellf).reshape(1, 1, 3, 3).expand(1, n, 3, 3).contiguous(),
                pbc=(pbc.reshape(1, 1, 3).to(f32).expand(1, n, 3)).contiguous(),
                amask=(sid >= 0).to(torch.int32).reshape(1, n),
                sid=sid.to(torch.int32).reshape(1, n),
            )
        tl = self._tl
        envs = list(dict.fromkeys(self.envelopes))
        tr, tc = -(-n // _TL.RT), -(-n // _TL.CT)
        full_t = tr * tc
        caps = self._tile_caps.get(
            n
        )  # PER ENVELOPE: (CAPT, CAPE) of each distinct dense envelope (a short one needs a tenth of the 30 A one's tables)
        if (
            caps is None
        ):  # the first call: size each envelope from its own counts, one scratch table at a time (the dense bound of a 40k system would not fit 15 times)
            bound = (
                min(full_t, _TL.INT32_TILES),
                max(4096, int(0.02 * full_t * _TL.RT * _TL.CT)),
            )  # the build's lb indexing is int32 (<= 524287 tiles)
            caps = {}
            scratch = None
            for e in envs:
                prm = self._tile_prm.get(e)
                if prm is None:
                    prm = self._tile_prm[e] = torch.tensor(e, dtype=f32, device=dev)
                cap = bound
                for _ in range(6):
                    if scratch is None or scratch.cap_t != cap[0] or scratch.cap_e != cap[1]:
                        scratch = None  # free before the larger allocation
                        scratch = _TL.alloc_tables(n, cap[0], cap[1], dev)
                    _TL.build(
                        tl.pos, tl.cell, tl.inv, tl.pbc, tl.amask, tl.sid, prm, PD_DELTA, scratch
                    )
                    c3 = scratch.counts[0].cpu()
                    need_t, need_e = int(c3[0]), int(c3[1])
                    if int(c3[2]) == 0:
                        break
                    cap = (
                        min(
                            full_t,
                            _TL.INT32_TILES,
                            max(int(1.3 * need_t) + 8, 2 * cap[0] if need_t >= cap[0] else cap[0]),
                        ),
                        max(int(1.3 * need_e) + 4096, 2 * cap[1] if need_e >= cap[1] else cap[1]),
                    )
                else:
                    raise BundleUnsupported(
                        "periodic tiles: capacity growth did not converge",
                        "periodic_tiles_capacity",
                    )
                caps[e] = _steady_tile_caps(need_t, need_e, full_t, n)
            scratch = None
            sh = (max(c[0] for c in caps.values()), max(c[1] for c in caps.values()))
            caps = dict.fromkeys(
                envs, sh
            )  # ONE (CAPT, CAPE) for all envelopes: the forward's per-shape state (its workspaces are as large as the tables at 16k) is keyed by it
            self._tiles = {}
            _release_retired()  # new capacities = a new shape: hand back what the bundles' arena growth retired (no-op under a live graph)
        if any(int(t.rowptr.shape[1]) != tr + 1 for t in self._tiles.values()):
            # the held tables were built for another atom count (an earlier structure of this step, or a capture's tables handed back by
            # ``CapturedTableStep._tiles_stage``): rowptr is (1, TR + 1), N1 -> N2 -> N1
            # with equal bucketed capacities built N1 into N2's tables; H100 refused the rowptr shape, sm100 has no such check)
            self._tiles = {}
            ROUTE_LOG["tiles_rebuilt_for_n"] = int(ROUTE_LOG.get("tiles_rebuilt_for_n", 0)) + 1
            _release_retired()  # a new atom count: as above
        todo = [
            e
            for e in envs
            if e not in self._tiles or (self._tiles[e].cap_t, self._tiles[e].cap_e) != caps[e]
        ]
        for _ in range(6):
            for e in todo:
                if e not in self._tiles or (self._tiles[e].cap_t, self._tiles[e].cap_e) != caps[e]:
                    self._tiles.pop(e, None)
                    self._tiles[e] = _TL.alloc_tables(n, caps[e][0], caps[e][1], dev)
            for e in envs:  # every envelope is rebuilt each call (the geometry moves); only a resized one is reallocated
                prm = self._tile_prm.get(e)
                if prm is None:
                    prm = self._tile_prm[e] = torch.tensor(e, dtype=f32, device=dev)
                _TL.build(
                    tl.pos, tl.cell, tl.inv, tl.pbc, tl.amask, tl.sid, prm, PD_DELTA, self._tiles[e]
                )
            cnt = torch.stack([self._tiles[e].counts[0] for e in envs])
            big = (
                n > 32 * _TL.FWD_LMAX
            )  # past 32 LMAX rows: the longest kept list of each envelope rides the same host read
            if big:
                km = torch.stack([self._tiles[e].rowptr[0].diff().max() for e in envs])
                cnt = torch.cat([cnt, km.to(cnt.dtype).view(-1, 1)], 1)
            cnt = cnt.cpu()  # ONE host read per call (eager stage)
            self.tile_counts = {e: (int(cnt[i, 0]), int(cnt[i, 1])) for i, e in enumerate(envs)}
            todo = []
            for i, e in enumerate(envs):
                if (
                    int(cnt[i, 2]) != 0
                ):  # counts may be the true totals or clipped at the capacity: grow past both
                    ct, ce = caps[e]
                    nt, ne = int(cnt[i, 0]), int(cnt[i, 1])
                    caps[e] = (
                        min(
                            full_t,
                            _TL.INT32_TILES,
                            _cap_bucket(max(int(1.3 * nt) + 8, 2 * ct if nt >= ct else ct)),
                        ),
                        _cap_bucket(max(int(1.3 * ne) + 4096, 2 * ce if ne >= ce else ce)),
                    )
                    todo.append(e)
            if todo:
                sh = (max(c[0] for c in caps.values()), max(c[1] for c in caps.values()))
                caps = dict.fromkeys(envs, sh)
                todo = list(envs)
            if not todo:
                if big:
                    check_tile_lists(n, int(cnt[:, 3].max()))
                self._tile_caps[n] = caps
                return
        raise BundleUnsupported(
            "periodic tiles: capacity growth did not converge", "periodic_tiles_capacity"
        )

    def prepare(
        self,
        pos: Tensor,
        cell: Tensor,
        pbc: Tensor,
        z: Tensor,
        dataset_id: Tensor,
        sid: Tensor | None = None,
    ):
        """Host preparation (eager): wrap, pad to 128, the route's size checks, the tables / tiles, the geometry. Returns ``P`` (the prepared call of
        :class:`~.periodic_dense_step.ExternalGeometryStep`)."""
        pipe, spec, dev = self.pipe, self.pipe.spec, self.pipe.device
        n_in = int(pos.shape[0])
        if not bool(pbc.bool().any()):
            raise ValueError(
                "PeriodicDenseStep: a non-periodic system has no images (the plain release route serves it)"
            )
        pos = _wrapped(pos.to(dev), cell.to(dev), pbc.to(dev))
        sid = (
            torch.zeros(n_in, dtype=torch.int32, device=dev)
            if sid is None
            else sid.reshape(n_in).to(device=dev, dtype=torch.int32)
        )
        n = -(-n_in // 128) * 128
        self._pd_rows = n  # the gradient embedding plans' row count (the FUSED_EMBEDDING wide-from-list admission)
        if (
            n != n_in
        ):  # padding rows: copies of the last atom, sid -1 (no neighbours, nobody's neighbour, zero energy)
            pos = torch.cat([pos, pos[-1:].expand(n - n_in, 3)])
            z = torch.cat([z.to(dev), z.to(dev)[-1:].expand(n - n_in)])
            sid = torch.cat([sid, torch.full((n - n_in,), -1, dtype=torch.int32, device=dev)])
        hm_tab = pipe.embedding_w["dataset_head_mask"]
        hm = hm_tab[dataset_id.reshape(-1)[0]].reshape(1, -1).expand(n, -1).float()
        hl = spec.group_heads[0]
        if not bool((hm[:, hl:] != 0).any()):
            raise ValueError(
                "PeriodicDenseStep: the dense heads are dead for this dataset (the plain periodic route serves it)"
            )
        self._call_route = self.route
        # past the tiles' validated range: refused, typed (``periodic_tiles_size`` / ``periodic_tiles_heads``)
        check_tiles_size(n, int(hm.shape[1]) - hl, dev, pipe.precision.value, spec.head_kind)
        self._tiles_prepare(pos, cell.to(dev), pbc.to(dev), sid, n)

        # STABLE SHAPES across calls (an MD run): the layer sessions are keyed by the list width, so it is held at a capacity with
        # hysteresis (the list width at the first live width + 32, grown only on overflow);
        # without it every moved frame re-planned its sessions. ONE width per structure:
        # the FIRST call already builds at the held width (live + 32, rounded to 32) and a capture takes the same width
        # (``CapturedTableStep``), because the default-class reach list forward's fp32 accumulation depends on the padded width (replay at
        # 192 vs eager at 128: dE 3.4e-6 .. 1.2e-5 eV/atom on water 999, high-precision: bitwise at any width). Only an
        # overflow regrow changes the width (one step, documented with the pdcap cells). The held width is at least PD_LIST_SLOTS_FLOOR: the
        # default-class list forward switches to its slot-split + merge path above 160 slots (list_attn_fwd_bf16 list_fwd_general ``C > 160``), and the
        # two paths sum in a different order (water 999: 1.25e-5 eV/atom small, 8e-7 mid, owner slot; each path is width-invariant on its
        # own, 128 == 160 and 192 == 224 bitwise). At >= 192 every call takes the split path, so a regrow no longer steps the energy either
        # . It is also the faster path (replays -6 % vs 160).
        def build(slots, live):
            return build_home_geometry(
                pos, cell.to(dev), pbc.to(dev), sid, hm, list_cutoff=pd_list_cutoff(pipe), dense_cutoff=float(spec.cutoff_caps[-1]),
                slots=slots, native=pipe.native, live_capacity=live, live_margin=32 if live else 0,
            )  # fmt: skip

        first = self._slots_cap is None
        geo = build(self.slots if first else self._slots_cap, first and self.live_capacity)
        cnt = int(geo.nbr_cnt.max()) if geo.nbr_cnt.numel() else 0
        if (
            not first and cnt > self._slots_cap
        ):  # the held width overflowed: grow it (<= slots) and rebuild
            self._slots_cap = min(int(self.slots), -(-(cnt + 32) // 32) * 32)
            geo = build(self._slots_cap, False)
        floor = min(int(self.slots), PD_LIST_SLOTS_FLOOR)
        if (
            first and list_width(geo.g) < floor
        ):  # the live width is below the floor: the first call's one rebuild at the floor
            geo = build(floor, False)
        self._check_lists(geo)
        if first:
            self._slots_cap = min(
                int(self.slots), int(self.slots_eff)
            )  # the first build ran at the held width
        return SimpleNamespace(
            geo=geo, nr=n, owned_pos=pos, owned_z=z.to(dev).long(), owned_sid=sid, n_in=n_in
        )  # fmt: skip

    def run(self, pos, cell, pbc, z, dataset_id, charge=None, spin=None, *, sid=None):
        """Direct heads: energy / forces / stress of the system (forces for the ``n`` input rows)."""
        P = self.prepare(pos, cell, pbc, z, dataset_id, sid)
        out = self._forward(
            P,
            cell.to(self.pipe.device),
            pbc.to(self.pipe.device),
            dataset_id,
            charge,
            spin,
        )
        if out.forces is not None and P.n_in != P.nr:
            out.forces = out.forces[: P.n_in]
        return out

    def _tile_tc_slot(self, layer: int, device) -> Tensor:
        """The tiles backward's ``dcell`` destination of ``layer``: a slot of the step's zeroed per-layer stack (allocated on first use, before
        any capture: the first call of a structure is eager), summed into the virial once per step by :meth:`_flush_tile_virial`."""
        n = max(len(self.envelopes), layer + 1)
        if (
            self._tile_tc is None
            or int(self._tile_tc.shape[0]) < n
            or self._tile_tc.device != torch.device(device)
        ):
            self._tile_tc = torch.zeros(n, 1, 3, 3, dtype=torch.float32, device=device)
        self._tile_tc_dirty = True
        return self._tile_tc[layer]

    def _flush_tile_virial(self) -> None:
        """The tiles route's strain virial: ``virial += cell^T (sum over layers of the cell cotangents)``, then the stack is zeroed for the
        next step (layers the step did not run stay zero). One reduction + one matmul + one add + one zero per step instead of a matmul and an
        add per layer. Changes the summation order against the per-layer adds (fp32, ~1e-7 relative in the stress; energy / forces untouched)."""
        if not self._tile_tc_dirty or self._virial is None:
            return  # no tiles backward wrote a slot this step (the tables route): nothing to add, no launches
        _SC.virial_flush(self._virial, self._tcell.float(), self._tile_tc)  # one CuTe launch
        self._tile_tc_dirty = False

    def run_grad(
        self,
        pos,
        cell,
        pbc,
        z,
        dataset_id,
        charge=None,
        spin=None,
        *,
        want_stress: bool = False,
        sid=None,
    ):
        """Gradient heads: energy, forces = -dE/dpos (the ``n`` input rows), stress = (virial + the tables' / tiles' strain part) / V."""
        spec, dev = self.pipe.spec, self.pipe.device
        if spec.head_kind != "gradient":
            raise ValueError("run_grad needs a gradient head (direct heads: run)")
        P = self.prepare(pos, cell, pbc, z, dataset_id, sid)
        virial = self._virial = torch.zeros(
            3, 3, dtype=torch.float32, device=dev
        )  # the tables' / tiles' strain part (cell^T dcell), one buffer
        cell_d = cell.to(dev)
        out = self._forward_grad(P, cell_d, pbc.to(dev), dataset_id, charge, spin)
        self._flush_tile_virial()
        stress = out.stress
        if stress is not None:
            v = virial
            v = 0.5 * (v + v.t())
            cl = cell_d.float()
            vol = (cl[0] * torch.linalg.cross(cl[1], cl[2])).sum().abs().clamp_min(1e-12)
            stress = stress + v.reshape(1, 9).index_select(1, self._voigt_idx) / vol
        self._virial = None
        forces = out.forces[: P.n_in] if P.n_in != P.nr else out.forces
        return StepOutputs(out.energy, forces, stress)

    def capture(
        self,
        pos,
        cell,
        pbc,
        z,
        dataset_id,
        charge=None,
        spin=None,
        *,
        sid=None,
        want_stress: bool = False,
        warmup: int = 2,
    ):
        """Record the MODEL part of one step (embedding -> layer stack -> head, plus the backward chain of a gradient head) for the
        geometry of ``pos`` into ONE CUDA graph, after ``warmup`` eager runs (plans, workspaces, kernel compiles). The geometry /
        table stages stay outside (host-sized: rebuilt eagerly when the structure moves). Returns ``(graph, outputs)``;
        each ``graph.replay()`` rewrites ``outputs`` (the strain virial is zeroed inside the graph)."""
        dev = torch.device(self.pipe.device)
        if dev.type != "cuda":
            raise RuntimeError("PeriodicDenseStep.capture needs a CUDA pipeline")
        grad = self.pipe.spec.head_kind == "gradient"
        P = self.prepare(pos, cell, pbc, z, dataset_id, sid)
        cell_d, pbc_d = cell.to(dev), pbc.to(dev)
        virial = torch.zeros(3, 3, dtype=torch.float32, device=dev) if grad else None

        def body():
            if grad:
                virial.zero_()
                out = self._forward_grad(P, cell_d, pbc_d, dataset_id, charge, spin)
                self._flush_tile_virial()
                return out
            return self._forward(P, cell_d, pbc_d, dataset_id, charge, spin)

        side = _side_stream(
            dev
        )  # cached: a new stream per capture leaks a cuBLAS workspace each (graph_count.side_stream)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(max(1, int(warmup))):
                body()
        torch.cuda.current_stream(dev).wait_stream(side)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        count_graph(
            g
        )  # live until collected: the bundles' workspaces it records are not freed meanwhile (graph_count)
        with torch.cuda.graph(g):
            out = body()
        return g, out


def _inv3(c: Tensor) -> Tensor:
    """The inverse of a 3 x 3 matrix in closed form (adjugate / determinant, fp64 inside): no host sync, capturable."""
    m = c.double()
    a, b, cc = m[0], m[1], m[2]
    adj = torch.stack(
        [torch.linalg.cross(b, cc), torch.linalg.cross(cc, a), torch.linalg.cross(a, b)], dim=1
    )  # columns
    det = (a * torch.linalg.cross(b, cc)).sum()
    return (adj / det).to(c.dtype)


PERIODIC_ROUTES = ("auto", "tiles")


def resolve_periodic_route(asked: str | None, pipe) -> tuple[str, str]:
    """``OptimizedOptions.periodic_route`` -> ``(route, reason)``. ``auto`` (default) / ``tiles``: the TILES route on every architecture where the
    tiles bundles load (:func:`tiles_available`; sm100 / sm90 / sm80, gradient and direct heads, the students zero-head-padded), at every size of
    their validated range (past it: refused per call, typed ``periodic_tiles_size``); where they do not load, refused typed
    (``periodic_route_tiles_unavailable``)."""
    asked = str(asked or "auto")
    if asked not in PERIODIC_ROUTES:
        raise ValueError(f"periodic_route must be one of {PERIODIC_ROUTES}, got {asked!r}")
    spec = pipe.spec
    cls = pipe.precision.value
    why = tiles_available(
        128, int(spec.heads) - int(spec.group_heads[0]), pipe.device, spec.head_kind, cls
    )
    if why is not None:
        raise BundleUnsupported(
            f"resolve_periodic_route: periodic_route={asked!r} ({cls} {spec.head_kind} head): the tiles route cannot run here ({why}); the "
            "periodic dense release route is tiles only",
            PERIODIC_ROUTE_TILES_UNAVAILABLE,
        )
    return "tiles", f"tiles ({asked}: {cls} {spec.head_kind} head)"


class PeriodicDenseSession:
    """The release runtime's periodic dense state for ONE pipeline: the route (:func:`resolve_periodic_route`), the step, the image-list
    capacity growth and -- gradient head, ``cuda_graph`` -- a :class:`CapturedTableStep` per STRUCTURE (atom count, species,
    dataset, sample rows, pbc, charge, spin), captured at the structure's ``capture_on_call``-th call (the release's other buckets do the
    same) and replayed on every later call with the new positions AND cell (an NPT cell inside the captured shift superset replays; a
    flagged replay -- list / tile overflow -- is discarded, recomputed eagerly, and the structure re-captured at its next call).

    ``stats`` (the runtime exposes it as ``pd_stats``): calls, eager_calls, captures, recaptures, replays, discarded, capture_refusals."""

    def __init__(self, pipe, *, route: str | None = "auto", slots: int = 256, cuda_graph: bool = True, capture_on_call: int = 2,
                 max_cached: int = 3) -> None:  # fmt: skip
        self.pipe = pipe
        self.asked = str(route or "auto")
        self.route, self.reason = resolve_periodic_route(self.asked, pipe)
        self.slots = int(slots)
        self.graph = (
            bool(cuda_graph) and self.route == "tiles" and pipe.spec.head_kind == "gradient"
        )
        self.graph = self.graph and torch.device(pipe.device).type == "cuda"
        self.capture_on_call = max(1, int(capture_on_call))
        self.max_cached = max(1, int(max_cached))
        self.step: PeriodicDenseStep | None = None
        self._caps: dict = {}  # structure key -> CapturedTableStep (insertion order = LRU)
        self._seen: dict = {}  # structure key -> eager calls since its last (re)capture
        self._stale: set = set()
        self.stats = dict.fromkeys(
            (
                "calls",
                "eager_calls",
                "captures",
                "recaptures",
                "replays",
                "discarded",
                "capture_refusals",
            ),
            0,
        )
        _log.warning(
            "periodic dense route: %s%s",
            self.reason,
            " + CapturedTableStep (cuda_graph)" if self.graph else "",
        )

    def _make_step(self):
        if self.step is None or self.step.slots != self.slots:
            self.drop()
            if self.step is not None:
                self.step.close()
            self.step = PeriodicDenseStep(
                self.pipe, slots=self.slots, route=self.route, reason=self.reason
            )
        return self.step

    def _oom_refusal(self, pos, exc) -> MemoryBudgetExceeded:
        """A device out-of-memory inside the step, as a TYPED refusal (the runtime's canonical execution / the strict error names it): the session's
        step, captures and the package workspaces are released first, so the process can serve the next (smaller) structure."""
        n = int(pos.shape[0])
        ran = str(getattr(self.step, "_call_route", None) or self.route)  # the route THIS call ran
        self.close()
        _PT.drop_ws()  # the package workspaces of the tiles backward / glue (this session's captures are gone with close)
        _release_retired()
        torch.cuda.empty_cache()
        held = {
            "tiles": "the tiles route keeps every dense layer's tile tables (lb: 16 KiB per kept 128 x 32 tile) for the backward",
        }.get(ran, "")
        return MemoryBudgetExceeded(
            f"periodic dense: {n} atoms: DEVICE OUT OF MEMORY on the {ran} route"
            + (f" (session route {self.route})" if ran != self.route else "")
            + f" ({str(exc).splitlines()[0][:160]})"
            + (f"; {held}" if held else "")
        )

    def drop(self) -> None:
        """Forget every captured structure (a re-plan: the step's list capacity changed)."""
        for cap in list(self._caps.values()):
            self._forget(cap)
        self._caps.clear()
        self._seen.clear()

    @staticmethod
    def _forget(cap) -> None:
        """Destroy a capture's graph, THEN release its pins on the step (an arena only it held is freed)."""
        cap.graph = None  # graph_count's finalizer (count_graph at construction) drops the live count once the graph object is gone
        cap.step.unpin(getattr(cap, "pins", set()))

    def close(self) -> None:
        self.drop()
        if self.step is not None:
            self.step.close()
            self.step = None
        # the graphs are gone (their finalizers ran): with no other counted graph in the process, the bundles' cached workspaces go back
        # to the allocator too (bundle_state.release_all; a no-op while any graph is live)
        _release_all()

    @staticmethod
    def _key(pos, pbc, z, dataset_id, sid, charge, spin):
        def h(t):
            return None if t is None else tuple(t.reshape(-1).tolist())

        return (int(pos.shape[0]), h(z), h(dataset_id), h(sid), h(pbc), h(charge), h(spin))

    def run(self, pos, cell, pbc, z, dataset_id, charge=None, spin=None, *, sid=None):
        """Direct heads: eager (the captured step is gradient-only)."""
        self.stats["calls"] += 1
        for _ in range(6):
            st = self._make_step()
            try:
                out = st.run(pos, cell, pbc, z, dataset_id, charge, spin, sid=sid)
            except ListCapacityExceeded as exc:
                self.slots = min(8192, -(-int(1.25 * exc.count + 32) // 32) * 32)
                continue
            except torch.OutOfMemoryError as exc:
                raise self._oom_refusal(pos, exc) from exc
            self.stats["eager_calls"] += 1
            return out
        raise BundleUnsupported(
            "periodic dense: image-list capacity retries exhausted", "periodic_slots"
        )

    def run_grad(
        self,
        pos,
        cell,
        pbc,
        z,
        dataset_id,
        charge=None,
        spin=None,
        *,
        want_stress: bool = False,
        sid=None,
        key=None,
    ):
        """Gradient heads: ``(energy (S, K), forces (n, 3), stress)`` -- a replay of the structure's captured step when there is one
        (outputs cloned), else the eager step. ``key``: the caller's host structure key (it must change whenever ``z`` / ``dataset_id``
        / ``sid`` / ``pbc`` / ``charge`` / ``spin`` change; the release runtime passes its ``structure_key`` + a host fingerprint), used
        instead of the per-call host hash of those tensors (6 device-to-host reads per call); ``None``: the hash, as before."""
        self.stats["calls"] += 1
        if not self.graph:
            key = None
        elif key is None:
            key = self._key(pos, pbc, z, dataset_id, sid, charge, spin)
        else:
            key = ("caller", key)  # its own namespace: never equal to a hashed key
        for _ in range(6):
            st = self._make_step()
            try:
                cap = self._caps.get(key) if key is not None else None
                if cap is None and key is not None:
                    seen = self._seen[key] = self._seen.get(key, 0) + 1
                    if seen >= self.capture_on_call:
                        cap = self._capture(
                            key, st, pos, cell, pbc, z, dataset_id, charge, spin, want_stress, sid
                        )
                if cap is not None:
                    d0 = cap.discarded
                    e, f, s = cap.run(pos, cell)
                    self.stats["replays"] += 1
                    if cap.discarded > d0:
                        self.stats["discarded"] += 1
                    res = StepOutputs(e.clone(), f.clone(), None if s is None else s.clone())
                    if cap.stale:  # re-capture at the structure's NEXT call (the flagged call was served eagerly)
                        self._forget(self._caps.pop(key))
                        self._seen[key] = self.capture_on_call - 1
                        self._stale.add(key)
                    return res
                out = st.run_grad(
                    pos, cell, pbc, z, dataset_id, charge, spin, want_stress=want_stress, sid=sid
                )
            except ListCapacityExceeded as exc:
                self.slots = min(8192, -(-int(1.25 * exc.count + 32) // 32) * 32)
                continue
            except torch.OutOfMemoryError as exc:
                raise self._oom_refusal(pos, exc) from exc
            self.stats["eager_calls"] += 1
            return out
        raise BundleUnsupported(
            "periodic dense: image-list capacity retries exhausted", "periodic_slots"
        )

    def _capture(self, key, st, pos, cell, pbc, z, dataset_id, charge, spin, want_stress, sid):
        # the graph bakes in the layer-session arena and the gradient workspaces it runs on: PIN them on the step, or the step's next eager
        # call with another row count / list width frees them (``_session`` drops the previous bucket's arena, the head / accumulator
        #  one calculator, a 40 A molecule box and a liquid box,
        # illegal address). Captures of one bucket share its arena (replays are serial); memory = the live buckets + the eager one.
        st._pin_rec = rec = set()
        try:
            cap = CapturedTableStep(
                st,
                pos,
                cell,
                pbc,
                z,
                dataset_id,
                sid=sid,
                charge=charge,
                spin=spin,
                want_stress=want_stress,
            )
            cap.pins = rec
            st.pin(rec)
        except BundleUnsupported as exc:  # the capture refuses the structure: served eagerly
            if exc.code == PERIODIC_DENSE_KERNEL_UNAVAILABLE:
                raise  # a missing kernel is not a capture-size refusal: the call is refused (typed), never served on a torch body
            self.stats["capture_refusals"] += 1
            self._seen[key] = -(10**9)  # do not retry this structure's capture
            _log.warning("periodic dense: capture refused (%s): this structure runs eagerly", exc)
            return None
        finally:
            st._pin_rec = None
        self.stats["captures"] += 1
        if key in self._stale:
            self._stale.discard(key)
            self.stats["recaptures"] += 1
        self._caps[key] = cap
        while len(self._caps) > self.max_cached:
            self._forget(self._caps.pop(next(iter(self._caps))))
        return cap


class CapturedTableStep:
    """The TABLE route's WHOLE gradient step in ONE CUDA graph for a fixed structure (atom count, species, sample, dataset): the wrap,
    the lattice list (fixed width), the per-envelope tables (fixed shift superset), the embedding / layer stack / head and the backward
    chain replay from the persistent ``pos`` / ``cell`` buffers. No host read inside the graph; three DEFERRED device flags, read once
    after each replay (``flags``: list overflow ``cnt > slots``, band overflow ``maxcount > KB``, shift overflow: the cell needs shifts
    beyond the captured superset, an NPT cell that shrank). A flagged replay is DISCARDED: that call is recomputed eagerly
    (``PeriodicDenseStep.run_grad``: it grows the list, refuses a band overflow typed) and the graph is
    marked ``stale`` (the caller re-captures). Gradient heads, the table route, one periodic system.

    ``slots_margin``: ``None`` (default): the step's held list width (``PeriodicDenseStep._slots_cap``), the width its eager calls run at, so a
    replay and the eager step it stands for compute at ONE width (the default-class list forward is width-sensitive); an int: list slots above the
    width of the capture's own preparation (rounded to 32; the graph leg's ``0`` = the live width); ``shift_margin``: extra shells per axis in the shift superset
    (1 = the cell may shrink by ~1 / (nb + 1) before a re-capture)."""

    def __init__(self, step, pos, cell, pbc, z, dataset_id, *, sid=None, charge=None, spin=None, want_stress=True,
                 slots_margin: int | None = None, shift_margin: int = 1, warmup: int = 2) -> None:  # fmt: skip
        if step.route != "tiles" or step.pipe.spec.head_kind != "gradient":
            raise ValueError("CapturedTableStep: the tiles route of a gradient head")
        dev = torch.device(step.pipe.device)
        if dev.type != "cuda":
            raise RuntimeError("CapturedTableStep needs a CUDA pipeline")
        self.step, self.dev, self.want_stress = step, dev, bool(want_stress)
        self.dataset_id, self.charge, self.spin = dataset_id, charge, spin
        P0 = step.prepare(
            pos, cell, pbc, z, dataset_id, sid
        )  # eager: validates, the band check, the first live list width
        self.tiles = True  # the only periodic dense route
        self.n, self.n_in = int(P0.nr), int(P0.n_in)
        if slots_margin is None:  # the eager held width (one width per structure)
            self.slots = int(step._slots_cap)
        else:
            self.slots = min(
                int(step.slots), -(-(int(step.slots_eff) + int(slots_margin)) // 32) * 32
            )
        self.pos_buf = (
            P0.owned_pos.detach().clone().to(torch.float32)
        )  # padded rows included (their positions stay)
        self.cell_buf = cell.detach().to(dev, torch.float32).clone()
        self.pbc = pbc.to(dev).bool()
        self.z, self.sid, self.hm = P0.owned_z, P0.owned_sid, P0.geo.g["head_mask"][0]
        self.flags = torch.zeros(3, dtype=torch.long, device=dev)
        # both routes take the zero-torch body where the glue kernels load (the tiles route used the torch body, ~60 geometry ops per
        # replay); the tiles route adds its tables, built in the graph at the capacities the eager call fixed, from the glue's per-atom layout
        # (Blackwell too: the glue is declared for sm_10x, periodic_tables.load_glue_backend; a kernel-mode capture without it is the typed refusal)
        self._native_prep(dev)
        self._tiles_prep(
            step
        )  # the tile build derives its shifts on the device (no shift superset)
        self.stale = False
        self.replays = self.discarded = 0
        side = _side_stream(
            dev
        )  # cached: a new stream per capture leaks a cuBLAS workspace each (graph_count.side_stream)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(max(1, int(warmup))):
                self._body()
        torch.cuda.current_stream(dev).wait_stream(side)
        torch.cuda.synchronize(dev)
        self.flags.zero_()
        self.graph = torch.cuda.CUDAGraph()
        count_graph(self.graph)  # live until collected (graph_count)
        with torch.cuda.graph(self.graph):
            self.out = self._body()

    def _tiles_prep(self, st) -> None:
        """The tiles route's persistent build inputs / tables (owned by the capture: an eager call that regrows ``st._tiles`` or re-assigns
        ``st._tl`` must not free what the graph writes): the per-atom pos / cell / inverse buffers refilled in the body, the structure-static
        pbc / amask / sid of the eager call, one table set per distinct envelope at the eager call's (CAPT, CAPE). An overflow (counts[2] != 0,
        the geometry grew past the capacity) is deferred band flag 1."""
        tl0, n = st._tl, self.n
        if self.native:  # the glue prep writes exactly the build's per-atom layout (pos / cell / inv / pbc / amask / sid, (1, n, ...)) every replay
            tin = self._tin
            self._tl = SimpleNamespace(
                pos=tin.pos, cell=tin.cell, inv=tin.inv, pbc=tin.pbc, amask=tin.amask, sid=tin.sid
            )
        else:
            self._tl = SimpleNamespace(pos=tl0.pos.clone(), cell=tl0.cell.clone(), inv=tl0.inv.clone(), pbc=tl0.pbc.clone(),
                                       amask=tl0.amask.clone(), sid=tl0.sid.clone())  # fmt: skip
        # every envelope's row pointers and counts are slices of ONE stacked buffer each, so the per-replay overflow check / clear of all
        # envelopes is a handful of launches instead of ~7 per envelope
        envs = list(st._tiles)
        tr1 = -(-n // _TL.RT) + 1
        # each envelope's slice starts on a 16-byte boundary (stride padded to 4 int32): the sm100 high-precision backward (periodic_bwd_six_term_large_n) assumes 16-byte aligned
        # operands
        self._rp_stack = torch.zeros(
            len(envs), 1, -(-tr1 // 4) * 4, dtype=torch.int32, device=self.dev
        )
        self._ct_stack = torch.zeros(len(envs), 1, 4, dtype=torch.int32, device=self.dev)
        self._tiles = {
            e: dataclasses.replace(
                _TL.alloc_tables(n, st._tiles[e].cap_t, st._tiles[e].cap_e, self.dev),
                rowptr=self._rp_stack[i, :, :tr1],
                counts=self._ct_stack[i, :, :3],
            )
            for i, e in enumerate(envs)
        }
        self._tile_prm = dict(st._tile_prm)
        self._tile_fwd = (
            st._tile_fwd
        )  # the forward's per-shape states (kept: the dict is the step's, never pruned)

    def _tiles_stage(self, pos, cell, inv) -> None:
        """The tile build of THIS replay's geometry into the capture's own tables + the deferred overflow flag."""
        st, tl, n = self.step, self._tl, self.n
        if self.native:
            # _emb_geom re-points tin.pos / tin.sid at the embedding plan's buffers (the glue prep writes THOSE) after _tiles_prep aliased
            # them: re-read them here, or the build reads the stale first buffers
            tl.pos, tl.sid = self._tin.pos, self._tin.sid
        with torch.profiler.record_function("pd.tables"):
            if (
                not self.native
            ):  # the native body's glue prep already wrote them (self._tl is its layout)
                tl.pos.copy_(pos.reshape(1, n, 3))
                tl.cell.copy_(cell.reshape(1, 1, 3, 3).expand(1, n, 3, 3))
                tl.inv.copy_(inv.reshape(1, 1, 3, 3).expand(1, n, 3, 3))
            # an overflowed build would keep the TRUE row pointers / totals (slot indices past CAPT): the dense forward / backward and the tables
            # backward of this (discarded) replay would walk past the tables. The native body passes
            # ``flag``: no
            # torch op here). The torch body (int64 flags) clears them on the stacked buffers.
            flag = self.flags[1:2] if self.native else None
            for e, tab in self._tiles.items():
                _TL.build(
                    tl.pos,
                    tl.cell,
                    tl.inv,
                    tl.pbc,
                    tl.amask,
                    tl.sid,
                    self._tile_prm[e],
                    PD_DELTA,
                    tab,
                    flag=flag,
                )
            if n > 32 * _TL.FWD_LMAX:
                # past 32 LMAX rows a kept list longer than the forward's LMAX is flagged like a table overflow (deferred, flags[1]): the replay is
                # discarded and the call recomputed eagerly, where the tile stage refuses it typed (periodic_tiles_list_overflow)
                for tab in self._tiles.values():
                    self.flags[1:2] += (tab.rowptr[0].diff().max() > _TL.FWD_LMAX).to(
                        self.flags.dtype
                    )
            if not self.native:
                ovf = self._ct_stack[:, 0, 2] != 0
                self.flags[1] += ovf.sum(dtype=self.flags.dtype)
                ok = (~ovf).to(torch.int32)
                self._rp_stack.mul_(ok.view(-1, 1, 1))
                self._ct_stack[:, 0, :2].mul_(ok.view(-1, 1))
        st._tl, st._tiles, st._tile_prm = tl, dict(self._tiles), self._tile_prm

    def _native_prep(self, dev) -> None:
        """The zero-torch body's persistent state: the table glue (``periodic_tables_glue.prep``: wrap + the per-atom cell / inverse /
        pbc / amask / sid layout + the flag / virial zeroing in ONE launch), the image-list builder on its outputs, the overflow flags by
        ``geom_glue.overflow``, the stress by ``periodic_tables_glue.stress_finish``; the structure-static masks / CSR / exchange built here.
        ``self.native`` False only under the reference ``kernel_impl`` (and off CUDA): the torch body. A kernel-mode capture whose glue / table kernel
        did not load (or lacks ``grad_finish``) is the typed ``periodic_dense_kernel_unavailable`` (``note_missing_kernel``), never the torch body."""
        high_precision = self.step.pipe.precision.value == "high_precision"
        want = dev.type == "cuda" and _PT._native_mode()
        glue = _PT.load_glue_backend(_PT.table_arch(dev, high_precision)) if want else None
        if want and glue is None:
            _PT.note_missing_kernel(
                "glue",
                "periodic_dense.CapturedTableStep.native_prep",
                _PT.table_arch(dev, high_precision),
            )
        self.native = bool(glue is not None and self.n % 4 == 0 and hasattr(glue, "grad_finish"))
        # the kernels loaded but cannot take this capture (an old glue bundle, N % 4): refused, not the torch body
        if want and not self.native:
            raise BundleUnsupported(
                f"CapturedTableStep: the native body cannot serve this capture (n={self.n}, glue.grad_finish={hasattr(glue, 'grad_finish')}); "
                "no torch body inside a kernel-mode capture",
                PERIODIC_DENSE_KERNEL_UNAVAILABLE,
            )
        if not self.native:
            return
        from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import file_module

        n, f32, i32 = self.n, torch.float32, torch.int32
        self._glue, self._gg = glue, file_module("geometry_prep/geom_glue.py")
        self.flags = torch.zeros(
            3, dtype=i32, device=dev
        )  # list / band / shift overflow words (zeroed by the prep launch)
        self._sid32 = self.sid.to(i32).contiguous()
        self._pbc_u8 = self.pbc.contiguous().view(torch.uint8)
        tin = SimpleNamespace(
            n=n, arch=_PT.table_arch(dev, high_precision)
        )  # the glue prep's per-atom layout (written every replay)
        tin.pos, tin.cell = (
            torch.zeros(1, n, 3, dtype=f32, device=dev),
            torch.zeros(1, n, 3, 3, dtype=f32, device=dev),
        )
        tin.inv, tin.pbc = (
            torch.zeros(1, n, 3, 3, dtype=f32, device=dev),
            torch.zeros(1, n, 3, dtype=f32, device=dev),
        )
        tin.amask, tin.sid = (
            torch.zeros(1, n, dtype=i32, device=dev),
            torch.zeros(1, n, dtype=i32, device=dev),
        )
        self._tin = tin
        self._am_bool = (self._sid32 >= 0)[None]
        self._colam = self._am_bool.to(i32)
        self._virial = torch.zeros(3, 3, dtype=f32, device=dev)
        self._stress_out = torch.zeros(1, 6, dtype=f32, device=dev)
        self._forces_out = torch.zeros(self.n_in, 3, dtype=f32, device=dev)
        self._sid64 = self.sid.to(torch.int64).contiguous()
        # the embedding glue's structure-static int32 mask, Z * mask and int32 dataset id (FUSED_EMBEDDING's / the moments' cast fallbacks skip)
        am32 = (self._sid32 >= 0).to(i32).contiguous()
        # the layers' int32 amask and head_mask * amask, ONCE per structure (normalize_layer_geom takes them as is: no per-call cast / product)
        self._amask32 = am32.reshape(1, n)
        self._hm_masked = (self.hm[None].to(f32) * am32.reshape(1, n, 1).to(f32)).contiguous()
        self._emb_glue = {
            "am32": am32,
            "zmask": (self.z.to(torch.int64) * am32.to(torch.int64)).reshape(1, n).contiguous(),
            "ds32": self.dataset_id.reshape(-1)[:1].to(device=dev, dtype=i32).contiguous(),
        }
        self._sid0 = torch.zeros(1, dtype=i32, device=dev)  # the band flag's sample id (one sample)
        tr = -(-n // 128)
        self._rowptr = torch.zeros(1, tr + 1, dtype=i32, device=dev)
        self._tcols = torch.full((1, 1), -1, dtype=i32, device=dev)

    def _body(self):
        """Everything from ``pos_buf`` / ``cell_buf`` to (energy, forces, stress): device work only."""
        if self.native:
            return self._body_native()
        st, dev, n = self.step, self.dev, self.n
        pipe = st.pipe
        cell = self.cell_buf
        inv = _inv3(cell)  # closed form: torch.linalg.inv (cuSOLVER info check) is not capturable
        # the wrap is the eager step's (``periodic_dense_step._wrapped``: fp64 ``wrap_positions``; capturable, no host sync): an fp32 formula here put 5e-7 A of
        # noise on the positions of every replay (2e-5 eV/A on water 999 atoms, sm90 only: sm100 takes the native glue body)
        pos = wrap_positions(self.pos_buf, cell, self.pbc)
        sid32 = self.sid.to(torch.int32)
        am = sid32 >= 0
        _, _, cell_pa, inv_pa, pbc_pa = cell_geometry_reference(
            cell[None], self.pbc[None], sid32[None]
        )
        cell_pa, inv_pa, pbc_pa = (
            cell_pa[0].contiguous(),
            inv_pa[0].contiguous(),
            pbc_pa[0].contiguous(),
        )
        with torch.profiler.record_function("pd.lists"):
            nd, ndist, ncol, cnt = image_lists(pos.contiguous(), cell_pa, inv_pa, pbc_pa, am.to(torch.int32), sid32,
                                               pd_list_cutoff(pipe), self.slots, 0, n, pipe.native)  # fmt: skip
        self.flags[0] += (cnt.max() > self.slots).to(torch.long)
        live = torch.arange(self.slots, device=dev)[None, :] < cnt.clamp(max=self.slots)[:, None]
        loc = torch.where(live, ncol, torch.zeros_like(ncol)).to(torch.int32).contiguous()
        self._tiles_stage(pos, cell, inv)
        st._tcell = cell
        tr = -(-n // 128)
        g = {
            "nbr_disp": nd[None],
            "nbr_dist": ndist[None],
            "nbr_col": loc[None],
            "pos": pos[None].contiguous(),
            "sid": sid32[None],
            "col_amask": am.to(torch.int32)[None],
            "amask": am[None],
            "head_mask": self.hm[None],
            "tile_rowptr": torch.zeros(1, tr + 1, dtype=torch.int32, device=dev),
            "tile_cols": torch.full((1, 1), -1, dtype=torch.int32, device=dev),
        }  # fmt: skip  -- the table route's reach call is list-only: an empty CSR
        geo = PeriodicGeometry(g=g, nbr_cnt=cnt)
        st.slots_eff = self.slots
        virial = st._virial = torch.zeros(3, 3, dtype=torch.float32, device=dev)
        st._call_route = "tiles"
        P = SimpleNamespace(geo=geo, nr=n, owned_pos=pos, owned_z=self.z, owned_sid=self.sid, n_in=self.n_in)  # fmt: skip
        out = st._forward_grad(P, cell, self.pbc, self.dataset_id, self.charge, self.spin)
        st._flush_tile_virial()
        stress = out.stress
        if stress is not None:
            v = 0.5 * (virial + virial.t())
            vol = (cell[0] * torch.linalg.cross(cell[1], cell[2])).sum().abs().clamp_min(1e-12)
            stress = stress + v.reshape(1, 9).index_select(1, st._voigt_idx) / vol
        return out.energy, out.forces[: self.n_in], stress

    def _emb_geom(self) -> dict:
        """The cached embedding forward plan's ``outputs.geom`` for this structure (``ExternalGeometryStep._grad_embedding_ws``, the plan the step's
        forward uses): the body builds pos / sid (the glue prep) and the image list (the builder) INTO it; the structure-static amask / head mask
        are written once (eager, before the capture)."""
        st = self.step
        _, _, eouts = st._grad_embedding_ws(self.n, st._grad_embedding_options(self.dataset_id))
        G = eouts.geom
        if getattr(self, "_emb_geom_id", None) != id(G):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "CapturedTableStep: the embedding geometry buffers changed under capture (warm the body eagerly first)"
                )
            self._tin.pos, self._tin.sid = G["pos"], G["sid"]
            G["amask"].copy_(self._am_bool)
            G["head_mask"].copy_(self.hm[None])
            # the structure-static tail the embedding's external-geometry node would rebuild every call (P.emb_static_tail): written once
            G["tile_rowptr"].zero_()
            G["tile_cols"].fill_(-1)
            gmt = st.pipe.embedding_w["dataset_embed_group_mask"]
            G["group_mask"].copy_(
                gmt[self.dataset_id.reshape(-1)[:1].to(gmt.device)].reshape(1, 1, -1)
                * self._am_bool.unsqueeze(-1)
            )
            eouts.overflow.zero_()
            self._cnt = torch.zeros(self.n, dtype=torch.int32, device=self.dev)
            self._emb_geom_id = id(G)
        return G

    def _body_native(self):
        """The zero-torch body: CuTe launches only (the glue prep, the list builder, the overflow words, the table kernels, the layer stack,
        the stress finish). The shift-superset flag is the torch stand-in's only (the native table kernels bound the shifts themselves)."""
        st, n, pipe, tin = self.step, self.n, self.step.pipe, self._tin
        cell = self.cell_buf
        st.slots_eff, st._pd_rows = self.slots, n
        G = self._emb_geom()  # the embedding plan's own geometry buffers: built in place, its external-geometry copy skips
        self._glue.prep(self.pos_buf, cell, self._pbc_u8, self._sid32, tin.pos, tin.cell, tin.inv, tin.pbc, tin.amask, tin.sid,
                        wrap=True, zero_i32=self.flags, zero_f32=self._virial)  # fmt: skip
        pos, sid32 = tin.pos[0], tin.sid[0]
        with torch.profiler.record_function("pd.lists"):
            cut = pd_list_cutoff(pipe)
            per_call, why = (
                list_call_rows(self.dev, self.slots) if pipe.native else (None, "reference")
            )
            if why is None and (per_call is None or int(per_call) >= n):
                from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
                    registry_module,
                )

                registry_module("list_images", self.dev).run(
                    pos, tin.cell[0], tin.inv[0], tin.pbc[0], tin.amask[0], sid32, cut, self.slots, 0, n,
                    G["nbr_disp"][0], G["nbr_dist"][0], G["nbr_col"][0], self._cnt,
                )  # fmt: skip
                nd, ndist, ncol, cnt = (
                    G["nbr_disp"][0],
                    G["nbr_dist"][0],
                    G["nbr_col"][0],
                    self._cnt,
                )
            else:
                nd, ndist, ncol, cnt = image_lists(pos, tin.cell[0], tin.inv[0], tin.pbc[0], tin.amask[0], sid32, cut, self.slots, 0, n,
                                                   pipe.native)  # fmt: skip
        self._gg.overflow(cnt, sid32, self.flags[0:1], self.slots, 1)
        self._tiles_stage(pos, cell, None)
        st._tcell = cell
        g = {
            "nbr_disp": nd[None],
            "nbr_dist": ndist[None],
            "nbr_col": ncol[None],
            "pos": tin.pos,
            "sid": tin.sid,
            "col_amask": self._colam,
            "amask": G["amask"],
            "head_mask": G["head_mask"],
            "tile_rowptr": self._rowptr,
            "tile_cols": self._tcols,
            "amask32": self._amask32,
            "hm_masked": self._hm_masked,
        }  # fmt: skip  -- the builder writes col 0 in its dead slots; the table route's reach call is list-only: an empty CSR
        geo = PeriodicGeometry(g=g, nbr_cnt=cnt)
        st.slots_eff = self.slots
        st._virial = self._virial
        st._call_route = "tiles"
        P = SimpleNamespace(geo=geo, nr=n, owned_pos=pos, owned_z=self.z, owned_sid=self.sid, n_in=self.n_in, owned_sid32=tin.sid,
                            owned_sid64=self._sid64, emb_static_tail=True, emb_glue=self._emb_glue, raw_outputs=True)  # fmt: skip
        out = st._forward_grad(P, cell, self.pbc, self.dataset_id, self.charge, self.spin)
        st._flush_tile_virial()  # the tiles route's per-layer cell cotangents -> the strain virial (once per step)
        # raw outputs (dpos, the embedding virial): forces = -dpos and the stress (+ the table strain virial) in ONE glue launch
        vir_emb = (
            out.stress.reshape(-1)[:9] if (out.stress is not None and self.want_stress) else None
        )
        self._glue.grad_finish(
            out.forces, self.n_in, self._forces_out, vir_emb, self._virial, cell, self._stress_out
        )
        return out.energy, self._forces_out, (self._stress_out if vir_emb is not None else None)

    def run(self, pos: Tensor, cell: Tensor | None = None):
        """One step: refill, replay, read the deferred flags (ONE host read). A flagged replay is recomputed eagerly (the step's own
        overflow handling) and the graph marked ``stale``. Returns ``(energy, forces (n, 3), stress)`` (the graph's buffers on a clean replay:
        clone what you keep)."""
        # The refill on CuTe, pos + cell in ONE launch
        _SC.refill_(
            self.pos_buf[: self.n_in],
            pos if pos.device == self.dev else pos.to(self.dev),
            self.cell_buf if cell is not None else None,
            None if cell is None else (cell if cell.device == self.dev else cell.to(self.dev)),
        )
        if not self.native:  # the native body zeroes its flag words in its first launch
            self.flags.zero_()
        self.graph.replay()
        self.replays += 1
        fl = self.flags.tolist()
        if any(fl):
            self.stale, self.discarded = True, self.discarded + 1
            _log.warning(
                "CapturedTableStep: replay flagged (list %d, band %d, shift %d): recomputed eagerly; re-capture",
                *fl,
            )
            st = self.step
            o = st.run_grad(pos, self.cell_buf, self.pbc, self.z[: self.n_in], self.dataset_id, self.charge, self.spin,
                            want_stress=self.want_stress, sid=self.sid[: self.n_in])  # fmt: skip
            return o.energy, o.forces, o.stress
        return self.out
