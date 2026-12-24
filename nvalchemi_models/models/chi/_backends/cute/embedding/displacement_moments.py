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

"""The disp-moments kernels (forward, backward and, once registered, double backward) as autograd functions, and
their torch references -- the layer-0 cutoff-group moments of the v3 embedding (``nvalchemi_models.models.chi._geometry.disp_basis``, which
owns the dispatch: shapes, host hints, graph parallelism).

:class:`_DmListMoments` (forward kernel, backward kernel) and :class:`_DmListMomentsBwd` (backward kernel; its backward is the force
loss's double backward: the registered kernel, :func:`register_dm_double_backward`, else the torch reference); :func:`dm_list_moments_rows_reference`
and :func:`dm_groups_moments_reference` (any group count, every pack: the fallback)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from nvalchemi_models.models.chi._backends.cute.attention.list_attention import kernel_precision
from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph
from nvalchemi_models.models.chi._layers.attention.capacity import list_far
from nvalchemi_models.models.chi._layers.attention.state import (
    ref_dtype as _ref_dtype,  # the torch references read it without the kernel package
)

__all__ = [
    "DmDoubleBackwardKernel",
    "dm_groups_moments_reference",
    "dm_list_moments_rows_reference",
    "register_dm_double_backward",
]


@dataclass(frozen=True)
class DmDoubleBackwardKernel:
    """The moments' double-backward kernel, registered by the training package (process-wide).

    ``launch(args, dd)`` returns ``(g2_nbr_disp, g2_pos, g2_eparams (P, 2, 3) per pack, g2_gocc, g2_gmom)`` (``args`` = the 15 common
    inputs + ``gocc, gmom``, ``dd`` = ``(dd_eparams, dd_nbr_disp, dd_pos)``; called at run time, never while tracing);
    ``impl(device)`` says ``"kernel"`` or ``"reference"`` for one call.
    """

    launch: Callable[[tuple, tuple], tuple]
    impl: Callable[[torch.device], str]


# nothing registered = the torch reference (double autograd through :func:`dm_list_moments_rows_reference`)
_DM_DOUBLE_BACKWARD: DmDoubleBackwardKernel | None = None


def register_dm_double_backward(kernel_: DmDoubleBackwardKernel | None) -> None:
    """Register (or, with ``None``, remove) the moments' double-backward kernel for this process."""
    global _DM_DOUBLE_BACKWARD
    _DM_DOUBLE_BACKWARD = kernel_


#  Production never changes them; the CPU plumbing tests
# (``test_dm_dbl_bwd.py``) switch them to fp64 / cpu with reference-math stand-ins of the three bundles, so the
# wrapper's first AND second derivatives can be checked against the autograd reference at fp64 precision.
_DM_F32 = torch.float32
_DM_DEVICE = "cuda"


def _dm_kernel_list(nbr_disp, nbr_dist, nbr_col, capacity: int, list_cutoff: float):
    """The image list at the kernels' ``capacity`` slots: a narrower list (``model.list_slots``) padded for ONE call
    (``disp`` 0, ``dist`` ``2 r_c``, ``col`` 0 -- ``pad_list_to_capacity``'s convention, bit for bit), else the list itself. Differentiable (a double backward reaches the narrow list through the pad)."""
    if int(nbr_dist.shape[2]) >= int(capacity):
        return nbr_disp, nbr_dist, nbr_col
    from nvalchemi_models.models.chi._layers.attention.state import pad_list_to_capacity

    return pad_list_to_capacity(
        nbr_disp, nbr_dist, nbr_col, int(capacity), 2.0 * float(list_cutoff), dtype=_DM_F32
    )


# ------------------------------------------------------------------------------------- row chunking past the int32
# extent The three dm bundles bind every operand as a FLAT 1-D dynamic CuTe layout (``top_impl._run_main``:
# ``from_dlpack(t.reshape(-1)).mark_layout_dynamic``; ``N`` / ``C`` are Int32 launch scalars), so a call's flattened
# ``nbr_disp (P, N, 1024, 3)`` -- 3072 fp32 per row -- must stay below 2^31 elements: ``P * N <= 699050`` rows
# (``chi_contract.PN_MAX``, checked by ``_pack_bounds``). The kernels' own address arithmetic is Int64 (``rowg0 *
# Int64(C) * Int64(3)``); the extent is a BINDING limit, so the wrapper keeps every call inside it instead. Row chunking
# is exact only when the rows are independent: the call has no dense group-1 pairs (the EMPTY tile CSR -- graph
# parallelism's owned rows, or any call with the wide group off), so each row's moments read only its own image list
# row, group mask, amask, sid and position (dm_fwd does not even take ``nbr_col``), and dm_bwd writes ``d_nbr_disp`` /
# ``dpos`` per row (its column terms are group 1's). Then a call over ``N`` rows equals consecutive calls over
# 128-aligned row slices (P == 1: every slice is a contiguous, 16-byte-aligned view). Below the limit nothing changes
# (one call, bitwise the old path). A one-pack call with dense group-1 pairs past the limit (a single-rank molecule
# above ~699k atoms) keeps raising in the contract:
DM_PN_MAX = 699_050  # = chi_contract.PN_MAX: (2^31 - 1) // 3072
DM_INT32_MAX = (1 << 31) - 1
DM_ROW_ALIGN = 128
DM_ROW_CHUNK: int | None = (
    None  # tests: force chunks of this many rows (multiple of 128) when legal
)


def dm_row_cap(capacity: int = 1024) -> int:
    """The most rows one dm call may take (a multiple of :data:`DM_ROW_ALIGN`): ``P * N <= DM_PN_MAX`` and the
    flattened ``(rows, capacity, 3)`` list below 2^31 elements."""
    cap = min(DM_PN_MAX, DM_INT32_MAX // (3 * max(int(capacity), 1)))
    return cap // DM_ROW_ALIGN * DM_ROW_ALIGN


def dm_row_chunks(
    p: int, n: int, capacity: int, rows_independent: bool
) -> list[tuple[int, int]] | None:
    """The row slices ``[(r0, r1), ...]`` the dm wrappers split a call into, or ``None`` = ONE call (every shape within
    the limit, and every call whose rows are not independent or that has several packs: the contract decides).

    Past the limit the rows split into the fewest equal 128-aligned chunks of at most :func:`dm_row_cap` rows (equal
    chunks keep every call in the same kernel shape class). :data:`DM_ROW_CHUNK` (a test patch) forces chunks of that
    size (rounded down to 128) whenever chunking is legal and ``n`` exceeds it -- the bitwise A/B against one call."""
    p, n = int(p), int(n)
    if p != 1 or not rows_independent or n < 1:
        return None
    forced = DM_ROW_CHUNK
    if forced is not None:
        step = int(forced) // DM_ROW_ALIGN * DM_ROW_ALIGN
        if step < DM_ROW_ALIGN:
            raise ValueError(f"DM_ROW_CHUNK={forced!r}: needs at least {DM_ROW_ALIGN} rows")
        step = min(step, dm_row_cap(capacity))
    else:
        if p * n <= DM_PN_MAX and p * n * 3 * int(capacity) <= DM_INT32_MAX:
            return None
        cap = dm_row_cap(capacity)
        k = math.ceil(n / cap)
        step = math.ceil(math.ceil(n / k) / DM_ROW_ALIGN) * DM_ROW_ALIGN
    if n <= step:
        return None
    return [(r0, min(n, r0 + step)) for r0 in range(0, n, step)]


def _dm_empty_csr_rows(rowptr: torch.Tensor, rows: int) -> torch.Tensor:
    """The empty tile CSR's ``rowptr`` for a ``rows``-row slice (zeros, ``(1, tiles + 1)``); ``cols`` passes through."""
    return torch.zeros(
        (1, -(-int(rows) // DM_ROW_ALIGN) + 1), dtype=rowptr.dtype, device=rowptr.device
    )


from nvalchemi_models.models.chi._geometry.moments import (  # noqa: E402
    _DM_REF_ROWS,
    dm_groups_moments_reference,
    dm_list_moments_rows_reference,
)


def _dm_dbl_impl(dev: torch.device) -> str:
    """``kernel`` or ``reference`` for one double-backward call: the registered kernel decides (nothing registered: the reference)."""
    reg = _DM_DOUBLE_BACKWARD
    return "reference" if reg is None else reg.impl(dev)


def _dm_cotangent(g: torch.Tensor | None, shape: tuple, dev: torch.device) -> torch.Tensor:
    """A second cotangent in the dm_dbl_bwd layout: contiguous ``_DM_F32``, zeros for an unused first-order output."""
    if g is None:
        return torch.zeros(shape, dtype=_DM_F32, device=dev)
    return g if (g.dtype == _DM_F32 and g.is_contiguous()) else g.to(_DM_F32).contiguous()


def _dm_dbl_bwd_reference(args: tuple, dd: tuple) -> tuple:
    """The same five outputs from :func:`dm_list_moments_rows_reference`: per pack and row chunk, the gradient of ``<dd,
    vjp(x; gocc, gmom)>`` by double autograd (the Hessian-vector product dm_dbl_bwd computes; fp64 for fp64 operands, else
    fp32). Any device; slow (the A/B anchor and the non-kernel fallback)."""
    (nbr_disp, nbr_dist, _col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, _wg, _wp, _rp, _cols,
     gocc, gmom) = args  # fmt: skip
    dd_ep, dd_nd, dd_pos = dd
    p_, n_, c_ = nbr_dist.shape
    g_, m_ = centers.shape
    dev = nbr_disp.device
    line = kernel_precision()
    dt = _ref_dtype(torch.float64 if nbr_disp.dtype == torch.float64 else torch.float32, line)
    g2_nd = torch.zeros((p_, n_, c_, 3), dtype=dt, device=dev)
    g2_pos = torch.zeros((p_, n_, 3), dtype=dt, device=dev)
    g2_ep = torch.zeros((p_, g_, 3), dtype=dt, device=dev)
    g2_gocc = torch.zeros((p_, n_, g_, m_), dtype=dt, device=dev)
    g2_gmom = torch.zeros((p_, n_, g_, m_, 3), dtype=dt, device=dev)
    cen, wid = centers.detach().to(dt), width.detach().to(dt)
    for b in range(p_):
        with torch.enable_grad():
            ep = eparams.detach().to(dt).requires_grad_(True)
            nd = nbr_disp[b].detach().to(dt).requires_grad_(True)
            ps = pos[b].detach().to(dt).requires_grad_(True)
            for a in range(0, n_, _DM_REF_ROWS):
                rows = slice(a, min(n_, a + _DM_REF_ROWS))
                go = gocc[b, rows].detach().to(dt).requires_grad_(True)
                gm = gmom[b, rows].detach().to(dt).requires_grad_(True)
                occ, mom = dm_list_moments_rows_reference(
                    nd,
                    nbr_dist[b],
                    ps,
                    amask[b],
                    sid[b],
                    cen,
                    wid,
                    ep,
                    group_mask[b],
                    list_cutoff,
                    rows,
                    precision=line,
                )
                l1 = (occ * go).sum() + (mom * gm).sum()
                firsts = torch.autograd.grad(l1, [ep, nd, ps], create_graph=True, allow_unused=True)
                l2 = l1.new_zeros(())
                for f, c in zip(firsts, (dd_ep[b], dd_nd[b], dd_pos[b]), strict=True):
                    if f is not None:
                        l2 = l2 + (f * c.to(dt)).sum()
                if not l2.requires_grad:
                    continue
                g = torch.autograd.grad(l2, [nd, ps, ep, go, gm], allow_unused=True)
                for acc, gi in zip(
                    (g2_nd[b], g2_pos[b], g2_ep[b], g2_gocc[b, rows], g2_gmom[b, rows]),
                    g,
                    strict=True,
                ):
                    if gi is not None:
                        acc.add_(gi.detach())
    return tuple(t.to(_DM_F32).contiguous() for t in (g2_nd, g2_pos, g2_ep, g2_gocc, g2_gmom))


# ------------------------------------------------------------------------------------------------ the kernel launches
# One launcher per bundle call, each an :class:`opaque.OpaqueKernel`: called directly in eager and in a CUDA-graph capture
# (the code the autograd functions always ran), a ``torch.library`` custom op with a shape-only fake while ``torch.compile``
# traces them (the compiled vjp split of gradient-force training; Dynamo must never trace the bundles' host code, whose
# sibling imports are not importable by name). The OUTPUT SHAPES live in the ``_dm_*_shapes`` helpers that BOTH the launch
# and its fake call, so the two cannot drift.


# ROUTE WITNESS (host side; it runs inside the launch below, i.e. at the REAL call, never in a traced region): ``DM_FWD_ROUTE_CALLS[(route, bundle)]`` counts the
# forwards each bundle served; the first call of each route logs one line ``dm_fwd: route=<kernel> bundle=<name> (class <kernel_precision>)``. (This variant has ONE accurate kernel for
# both classes: route ``kernel``, bundle ``dm_fwd``.)
DM_FWD_ROUTE_CALLS: dict = {}


def _note_route(route: str, bundle: str) -> None:
    key = (route, bundle)
    first = key not in DM_FWD_ROUTE_CALLS
    DM_FWD_ROUTE_CALLS[key] = DM_FWD_ROUTE_CALLS.get(key, 0) + 1
    if first:
        import logging

        logging.getLogger(__name__).info(
            "displacement_moments_forward: route=%s bundle=%s (class %s)",
            route,
            bundle,
            kernel_precision(),
        )


_DM_FWD_WS: dict = {}  # device -> the dm_fwd box pre-pass workspace (grown, never shrunk)
# A buffer that growth replaced is RETIRED here, never freed: a CUDA graph captured on the HF / training path holds the buffer's raw
# address, and a freed block is handed to the next same-size allocation (a replay then reads or writes someone else's memory). The
# retired buffers sum to less than the final one (growth at least doubles), and live for the process like the current one.
_DM_FWD_WS_RETIRED: list = []


def _dm_fwd_ws_args(k, dev, p: int, n: int) -> tuple:
    """The trailing ``gbox`` argument of a ``dm_fwd`` call through the already-looked-up bundle ``k``: ``(buffer,)`` where the shape needs the box pre-pass workspace, else ``()`` (the call keeps its old argument list)."""
    gb = _dm_fwd_gbox(k, dev, p, n)
    return () if gb is None else (gb,)


def _dm_fwd_gbox(k, dev, p: int, n: int):
    """The box pre-pass workspace of a ``dm_fwd`` call over ``p`` packs of ``n`` columns (``workspace_floats`` of the bundle; ``None`` below its 1024-column threshold). The bundle's ``run`` never allocates: this
    per-device buffer is allocated on the first call that needs it (the eager warm-up of a CUDA-graph capture) and reused by every later one, so a captured / replayed forward allocates nothing."""
    mod = getattr(
        k, "module", None
    )  # (the CPU plumbing tests swap the bundle for a stand-in without a module)
    if not hasattr(mod, "workspace_floats"):
        return None
    need = int(mod.workspace_floats(p, n))
    if need == 0:
        return None
    key = str(dev)
    buf = _DM_FWD_WS.get(key)
    if buf is None or buf.numel() < need:
        if buf is not None:
            _DM_FWD_WS_RETIRED.append(
                buf
            )  # keep the replaced buffer alive: a captured graph may still point into it
            need = max(
                need, 2 * buf.numel()
            )  # at least doubling bounds the retired total below the final buffer
        buf = _DM_FWD_WS[key] = torch.empty(need, dtype=_DM_F32, device=dev)
    return buf


def _dm_fwd_shapes(nbr_dist: Tensor) -> tuple[tuple, tuple]:
    """``(moment, occ)`` shapes of the dm_fwd call for a ``(P, N, C)`` list."""
    p_, n_ = nbr_dist.shape[:2]
    return (p_, n_, 2, 128, 3), (p_, n_, 2, 128)


def _dm_bwd_shapes(nbr_dist: Tensor) -> tuple[tuple, tuple, tuple]:
    """``(deparams, d_nbr_disp, dpos)`` shapes of the dm_bwd call."""
    p_, n_, c_ = nbr_dist.shape
    return (p_, 2, 3), (p_, n_, c_, 3), (p_, n_, 3)


def _dm_dbl_shapes(nbr_dist: Tensor, centers: Tensor) -> tuple[tuple, tuple, tuple, tuple, tuple]:
    """``(g2_nbr_disp, g2_pos, g2_eparams (per pack), g2_gocc, g2_gmom)`` shapes of the dm_dbl_bwd call."""
    p_, n_, c_ = nbr_dist.shape
    g_, m_ = centers.shape
    return (p_, n_, c_, 3), (p_, n_, 3), (p_, g_, 3), (p_, n_, g_, m_), (p_, n_, g_, m_, 3)


def _dm_fwd_launch(
    nbr_disp: Tensor,
    nbr_dist: Tensor,
    nbr_col: Tensor,
    pos: Tensor,
    amask: Tensor,
    sid: Tensor,
    centers: Tensor,
    width: Tensor,
    eparams: Tensor,
    group_mask: Tensor,
    list_cutoff: float,
    rowptr: Tensor,
    cols: Tensor,
    capacity: int,
    rows_independent: bool,
) -> tuple[Tensor, Tensor]:
    """The dm_fwd call(s): ``(moment (P, N, 2, 128, 3), occ (P, N, 2, 128))``, row-chunked past the int32 extent."""
    from nvalchemi_models.models.chi._kernels._operations import kernel

    p_, n_ = nbr_dist.shape[:2]
    dev = nbr_disp.device
    _note_route("kernel", "displacement_moments_forward")
    m_shape, o_shape = _dm_fwd_shapes(nbr_dist)
    occ = torch.empty(o_shape, dtype=_DM_F32, device=dev)
    moment = torch.empty(m_shape, dtype=_DM_F32, device=dev)
    chunks = dm_row_chunks(p_, n_, int(capacity), bool(rows_independent))
    if chunks is None:
        disp_k, dist_k, col_k = _dm_kernel_list(nbr_disp, nbr_dist, nbr_col, capacity, list_cutoff)
        k = kernel("displacement_moments_forward", dev)
        k.run(
            disp_k, dist_k, col_k, pos, amask, sid, centers, width, eparams, group_mask, float(list_cutoff), 0, 0,
            rowptr, cols, occ, moment, *_dm_fwd_ws_args(k, dev, p_, n_),
        )  # fmt: skip
        del disp_k, dist_k, col_k
    else:
        # past the int32 extent, rows independent (empty CSR): one call per 128-aligned row slice, the narrow list
        # padded per slice (no full 1024-slot copy); every slice of a P == 1 tensor is a contiguous view
        for r0, r1 in chunks:
            disp_k, dist_k, col_k = _dm_kernel_list(
                nbr_disp[:, r0:r1], nbr_dist[:, r0:r1], nbr_col[:, r0:r1], capacity, list_cutoff
            )
            k = kernel("displacement_moments_forward", dev)
            k.run(
                disp_k.contiguous(), dist_k.contiguous(), col_k.contiguous(), pos[:, r0:r1], amask[:, r0:r1],
                sid[:, r0:r1], centers, width, eparams, group_mask[:, r0:r1], float(list_cutoff), 0, 0,
                _dm_empty_csr_rows(rowptr, r1 - r0), cols, occ[:, r0:r1], moment[:, r0:r1],
                *_dm_fwd_ws_args(k, dev, p_, r1 - r0),
            )  # fmt: skip
            del disp_k, dist_k, col_k
    return moment, occ


def _dm_fwd_fake(
    nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, rowptr, cols,
    capacity, rows_independent,
):  # fmt: skip
    m_shape, o_shape = _dm_fwd_shapes(nbr_dist)
    return (
        torch.empty(m_shape, dtype=_DM_F32, device=nbr_disp.device),
        torch.empty(o_shape, dtype=_DM_F32, device=nbr_disp.device),
    )


_DM_FWD = OpaqueKernel("displacement_moments_forward", _dm_fwd_launch, _dm_fwd_fake)


def _dm_bwd_launch(
    nbr_disp: Tensor,
    nbr_dist: Tensor,
    nbr_col: Tensor,
    pos: Tensor,
    amask: Tensor,
    sid: Tensor,
    centers: Tensor,
    width: Tensor,
    eparams: Tensor,
    group_mask: Tensor,
    list_cutoff: float,
    want_geom: int,
    want_params: int,
    rowptr: Tensor,
    cols: Tensor,
    gocc: Tensor,
    gmom: Tensor,
    rows_independent: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """The dm_bwd call(s): ``(deparams (P, 2, 3) per pack, d_nbr_disp (P, N, C, 3), dpos (P, N, 3))``."""
    from nvalchemi_models.models.chi._kernels._operations import kernel

    p_, n_ = nbr_dist.shape[:2]
    c_ = nbr_dist.shape[2]
    dev = nbr_disp.device
    e_shape, d_shape, q_shape = _dm_bwd_shapes(nbr_dist)
    deparams = torch.empty(e_shape, dtype=_DM_F32, device=dev)
    d_nbr_disp = torch.empty(d_shape, dtype=_DM_F32, device=dev)
    dpos = torch.empty(q_shape, dtype=_DM_F32, device=dev)
    chunks = dm_row_chunks(p_, n_, c_, bool(rows_independent))
    if chunks is None:
        kernel("displacement_moments_backward", dev).run(
            nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff,
            want_geom, want_params, rowptr, cols, gocc, gmom, deparams, d_nbr_disp, dpos,
        )  # fmt: skip
    else:
        # past the int32 extent, rows independent (see ``dm_row_chunks``): d_nbr_disp / dpos per row slice
        # (contiguous views), the per-pack deparams summed over the slices
        deparams.zero_()
        part = torch.empty_like(deparams)
        for r0, r1 in chunks:
            kernel("displacement_moments_backward", dev).run(
                nbr_disp[:, r0:r1], nbr_dist[:, r0:r1], nbr_col[:, r0:r1], pos[:, r0:r1], amask[:, r0:r1],
                sid[:, r0:r1], centers, width, eparams, group_mask[:, r0:r1], list_cutoff, want_geom, want_params,
                _dm_empty_csr_rows(rowptr, r1 - r0), cols, gocc[:, r0:r1], gmom[:, r0:r1], part,
                d_nbr_disp[:, r0:r1], dpos[:, r0:r1],
            )  # fmt: skip
            deparams.add_(part)
    return deparams, d_nbr_disp, dpos


def _dm_bwd_fake(
    nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, want_geom,
    want_params, rowptr, cols, gocc, gmom, rows_independent,
):  # fmt: skip
    return tuple(
        torch.empty(sh, dtype=_DM_F32, device=nbr_disp.device) for sh in _dm_bwd_shapes(nbr_dist)
    )


_DM_BWD = OpaqueKernel("displacement_moments_backward", _dm_bwd_launch, _dm_bwd_fake)


def _dm_dbl_launch(
    nbr_disp: Tensor,
    nbr_dist: Tensor,
    nbr_col: Tensor,
    pos: Tensor,
    amask: Tensor,
    sid: Tensor,
    centers: Tensor,
    width: Tensor,
    eparams: Tensor,
    group_mask: Tensor,
    list_cutoff: float,
    want_geom: int,
    want_params: int,
    rowptr: Tensor,
    cols: Tensor,
    gocc: Tensor,
    gmom: Tensor,
    dd_ep: Tensor,
    dd_nd: Tensor,
    dd_pos: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """The double-backward call (the registered kernel or the torch reference: :func:`_dm_dbl_impl`, resolved here at run time, never while tracing)."""
    args = (
        nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, want_geom,
        want_params, rowptr, cols, gocc, gmom,
    )  # fmt: skip
    dd = (dd_ep, dd_nd, dd_pos)
    if _dm_dbl_impl(nbr_disp.device) == "kernel":
        return tuple(_DM_DOUBLE_BACKWARD.launch(args, dd))
    return tuple(_dm_dbl_bwd_reference(args, dd))


def _dm_dbl_fake(
    nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, want_geom,
    want_params, rowptr, cols, gocc, gmom, dd_ep, dd_nd, dd_pos,
):  # fmt: skip
    return tuple(
        torch.empty(sh, dtype=_DM_F32, device=nbr_disp.device)
        for sh in _dm_dbl_shapes(nbr_dist, centers)
    )


_DM_DBL_OP = OpaqueKernel("dm_dbl_bwd", _dm_dbl_launch, _dm_dbl_fake)


# ------------------------------------------------------------------------------------------------ autograd
# Both Functions are in the ``setup_context`` form and registered with Dynamo (``allow_in_graph``): the compiled vjp split
# traces their forward AND backward (``opaque``), so the double backward survives ``torch.compile`` + ``torch.func.vjp``.
class _DmListMoments(torch.autograd.Function):
    """``(moment (P, N, 2, 128, 3), occ (P, N, 2, 128))`` from the disp-moments bundles; the backward
    returns the gradients w.r.t. ``nbr_disp`` (distance dependence folded in), ``pos`` and the group envelope
    parameters ``eparams (2, 3)``. ``capacity``: the kernels' slot count (1024); a narrower list (``model.list_slots``)
    is padded per kernel call and SAVED narrow -- the embedding's saved tensors live for the whole step, so the padded
    copy must not (``list_capacity``).

    The backward is the autograd function :class:`_DmListMomentsBwd` (forward = the dm_bwd ``bwd_full`` call, backward = the
    double backward), so it is differentiable once more: the force loss of gradient-force TRAINING. A
    first-order backward runs exactly the dm_bwd call and returns its outputs bitwise (no graph is recorded)."""

    @staticmethod
    def forward(
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        amask,
        sid,
        centers,
        width,
        eparams,
        group_mask,
        list_cutoff,
        rowptr,
        cols,
        capacity=1024,
        rows_independent=False,
    ):  # type: ignore[override]
        moment, occ = _DM_FWD(
            nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, float(list_cutoff),
            rowptr, cols, int(capacity), bool(rows_independent),
        )  # fmt: skip
        return moment, occ

    @staticmethod
    def setup_context(ctx, inputs, output):
        (nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, rowptr, cols,
         *rest) = inputs  # fmt: skip
        capacity = rest[0] if len(rest) > 0 else 1024
        rows_independent = rest[1] if len(rest) > 1 else False
        ctx.list_cutoff = float(list_cutoff)
        ctx.capacity = int(capacity)
        ctx.rows_independent = bool(rows_independent)
        ctx.save_for_backward(
            nbr_disp,
            nbr_dist,
            nbr_col,
            pos,
            amask,
            sid,
            centers,
            width,
            eparams,
            group_mask,
            rowptr,
            cols,
        )

    @staticmethod
    def backward(ctx, gmom, gocc):  # type: ignore[override]
        # grad mode on = create_graph: the caller will differentiate these gradients again
        (
            nbr_disp,
            nbr_dist,
            nbr_col,
            pos,
            amask,
            sid,
            centers,
            width,
            eparams,
            group_mask,
            rowptr,
            cols,
        ) = ctx.saved_tensors
        need = ctx.needs_input_grad
        c_narrow = int(nbr_dist.shape[2])
        # a narrow list is padded for the call; under create_graph the pad is recorded, so the double backward's list
        # gradient reaches the narrow list through it (a first-order backward records nothing: the old call, bitwise)
        nbr_disp, nbr_dist, nbr_col = _dm_kernel_list(
            nbr_disp, nbr_dist, nbr_col, ctx.capacity, ctx.list_cutoff
        )
        want_geom = int(bool(need[0] or need[3]))
        want_params = int(bool(need[8]))
        deparams, d_nbr_disp, dpos = _DmListMomentsBwd.apply(
            nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, ctx.list_cutoff,
            want_geom, want_params, rowptr, cols, gocc, gmom, ctx.rows_independent,
        )  # fmt: skip
        if c_narrow < int(nbr_dist.shape[2]):
            # the padded slots are dead (no gradient): the narrow list's, as its own buffer (a view would keep the
            # 1024-slot gradient alive in autograd's accumulator for the rest of the backward)
            d_nbr_disp = d_nbr_disp[:, :, :c_narrow].contiguous()
        return (
            d_nbr_disp if need[0] else None,
            None,  # nbr_dist: the distance dependence is folded into d_nbr_disp
            None,  # nbr_col
            dpos if need[3] else None,
            None,  # amask
            None,  # sid
            None,  # centers (frozen)
            None,  # width (frozen)
            deparams.sum(dim=0) if need[8] else None,
            None,  # group_mask
            None,  # list_cutoff
            None,  # rowptr
            None,  # cols
            None,  # capacity
            None,  # rows_independent
        )


allow_in_graph(_DmListMoments)

# Public names of the provider contract (the model reads these, never the underscore names above, which stay free to change): the moments'
# fp32 dtype and device, the double-backward mode, and the autograd function. The accessors read the module state at call time.
list_moments = _DmListMoments


def moments_f32() -> torch.dtype:
    """The dtype of the moment kernels' operands and outputs (fp32; the fp64 plumbing tests switch it)."""
    return _DM_F32


def moments_device() -> str:
    """The device type the moment kernels run on (``cuda``)."""
    return _DM_DEVICE


class _DmListMomentsBwd(torch.autograd.Function):
    """The moments' BACKWARD as an autograd function. Forward = the ``dm_bwd`` call
    exactly as the first-order backward always made it: ``(deparams (P, 2, 3) per pack, d_nbr_disp (P, N, C, 3), dpos
    (P, N, 3))``. Backward = the double backward (the registered kernel, else the torch reference): given the second cotangents of those three
    outputs, the gradients w.r.t. ``nbr_disp``, ``pos``, ``eparams`` and the first cotangents ``gocc / gmom``

    dm_bwd and dm_dbl_bwd share the 15 common inputs and ``gocc / gmom`` (the saved tensors of this function are exactly what dm_bwd read);
    dm_dbl_bwd is the VJP of dm_bwd with BOTH flags on (it reads ``want_geom / want_params`` but computes every output), so the second
    cotangents of outputs a flag switched off are zeroed here, and ``dd_nbr_disp`` / ``dd_pos`` are zeroed where the
    first-order outputs are identically 0 (padding and self slots, padding atoms: the generator's input class), which
    changes nothing mathematically. ``dd_eparams`` = the ``(2, 3)`` cotangent on every pack (the wrapper sums the per-pack
    ``deparams``); ``g2_eparams`` is summed over packs. All buffers contiguous fp32 (``_DM_F32``)."""

    @staticmethod
    def forward(
        nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, want_geom,
        want_params, rowptr, cols, gocc, gmom, rows_independent=False,
    ):  # fmt: skip  # type: ignore[override]
        p_, n_ = nbr_dist.shape[:2]
        dev = nbr_disp.device
        gmom = _dm_cotangent(gmom, (p_, n_, 2, 128, 3), dev)
        gocc = _dm_cotangent(gocc, (p_, n_, 2, 128), dev)
        return _DM_BWD(
            nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, float(list_cutoff),
            int(want_geom), int(want_params), rowptr, cols, gocc, gmom, bool(rows_independent),
        )  # fmt: skip

    @staticmethod
    def setup_context(ctx, inputs, output):
        (nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, want_geom,
         want_params, rowptr, cols, gocc, gmom, *_rest) = inputs  # fmt: skip
        # what the double backward reads (references only; a first-order backward records no graph, so nothing is kept)
        p_, n_ = nbr_dist.shape[:2]
        dev = nbr_disp.device
        gmom = _dm_cotangent(gmom, (p_, n_, 2, 128, 3), dev)  # the operands the dm_bwd call read
        gocc = _dm_cotangent(gocc, (p_, n_, 2, 128), dev)
        ctx.scalars = (float(list_cutoff), int(want_geom), int(want_params))
        ctx.save_for_backward(
            nbr_disp,
            nbr_dist,
            nbr_col,
            pos,
            amask,
            sid,
            centers,
            width,
            eparams,
            group_mask,
            rowptr,
            cols,
            gocc,
            gmom,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, gdeparams, gd_nbr_disp, gdpos):  # type: ignore[override]
        (nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, rowptr, cols, gocc,
         gmom) = ctx.saved_tensors  # fmt: skip
        list_cutoff, want_geom, want_params = ctx.scalars
        need = ctx.needs_input_grad
        p_, n_, c_ = nbr_dist.shape
        g_ = centers.shape[0]
        dev = nbr_disp.device
        zero = torch.zeros((), dtype=_DM_F32, device=dev)
        if want_geom:
            live = ((nbr_dist > 0) & (nbr_dist < list_far(list_cutoff))).unsqueeze(-1)
            dd_nd = torch.where(
                live, _dm_cotangent(gd_nbr_disp, (p_, n_, c_, 3), dev), zero
            ).contiguous()
            real = (amask > 0).unsqueeze(-1)
            dd_pos = torch.where(real, _dm_cotangent(gdpos, (p_, n_, 3), dev), zero).contiguous()
        else:  # d_nbr_disp / dpos were written as constant zeros: their cotangents reach nothing
            dd_nd = torch.zeros((p_, n_, c_, 3), dtype=_DM_F32, device=dev)
            dd_pos = torch.zeros((p_, n_, 3), dtype=_DM_F32, device=dev)
        if want_params:
            dd_ep = _dm_cotangent(gdeparams, (p_, g_, 3), dev)
        else:
            dd_ep = torch.zeros((p_, g_, 3), dtype=_DM_F32, device=dev)
        g2 = _DM_DBL_OP(
            nbr_disp, nbr_dist, nbr_col, pos, amask, sid, centers, width, eparams, group_mask, list_cutoff, want_geom,
            want_params, rowptr, cols, gocc, gmom, dd_ep, dd_nd, dd_pos,
        )  # fmt: skip
        g2_nd, g2_pos, g2_ep, g2_gocc, g2_gmom = g2
        return (
            g2_nd if need[0] else None,
            None,  # nbr_dist (folded into nbr_disp)
            None,  # nbr_col
            g2_pos if need[3] else None,
            None,  # amask
            None,  # sid
            None,  # centers (frozen)
            None,  # width (frozen)
            g2_ep.sum(dim=0) if need[8] else None,
            None,  # group_mask
            None,  # list_cutoff
            None,  # want_geom
            None,  # want_params
            None,  # rowptr
            None,  # cols
            g2_gocc if need[15] else None,
            g2_gmom if need[16] else None,
            None,  # rows_independent
        )


allow_in_graph(_DmListMomentsBwd)
