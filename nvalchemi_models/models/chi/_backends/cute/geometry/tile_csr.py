# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""

Vectorised port of the reference ``build_tile_csr``: rows are 128-atom tiles in
the pack's (Morton-sorted) atom order; tile pair ``(a, b)`` is listed when both tiles hold a dense-live atom of a common
sample and the distance between their bounding boxes (over dense-live atoms) is below ``cutoff``. Any pair NOT listed has
no (i, j) with a live dense head inside the cutoff -- the hint is exact in that direction, conservative in the other.
Outputs ``tile_rowptr (P, T + 1)`` and ``tile_cols (P, T * T)`` int32 (-1 padded), ``T = ceil(N / tile)``.

No Python loop over tiles: per-tile boxes are block reductions over the ``(T, tile, 3)`` view, the pair test is one
(T, T) pass per pack up to ``HASH_MIN_TILES`` tiles and the spatial hash (``tile_hash``: O(T), same pair set) above it.
The square kernels' contract fixes ``tile_cols`` at ``(P, T * T)`` (their per-pack stride), so the square builder keeps
that layout either way (244 MB of int32 at 1M atoms). :func:`build_tile_csr_rect` is the graph-parallel (rectangular) builder: this rank's row tiles only, through the hash, ``tile_cols`` sized to the actual pair count -- no
``T x T`` anything.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from typing import Any

import torch

from nvalchemi_models.models.chi._geometry.tiles.boxes import TILE
from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT, resolve_bundle_file

# The builder mode (read per call; ``kernel_impl=reference`` -> torch): ``auto`` (default: the CuTe DSL builder where the DSL loads on CUDA and
# ``supports`` takes the inputs, else torch), ``cute`` (the kernel or an error), ``torch``.
TILE_CSR_FILE = KERNELS_ROOT / "common" / "tile_csr" / "tile_csr.py"
_TCSR_MOD: dict[str, Any] = {}
_TCSR_LOCK = threading.Lock()


_FORCED_TCSR: str | None = None


def _force_mode(mode: str | None) -> None:
    """Tests only: pin the tile-CSR builder to one of ('auto', 'cute', 'torch') (``None`` = follow ``kernel_impl``)."""
    global _FORCED_TCSR
    if mode is not None and mode not in ("auto", "cute", "torch"):
        raise ValueError(
            f"tile-CSR builder _force_mode: expected None or one of ('auto', 'cute', 'torch'), got {mode!r}"
        )
    _FORCED_TCSR = mode


def _tile_csr_mode() -> str:
    """``auto`` (the CuTe DSL kernel where it loads) or ``torch`` under ``kernel_impl=reference``; a test's :func:`_force_mode` wins."""
    if _FORCED_TCSR is not None:
        return _FORCED_TCSR
    from nvalchemi_models.models.chi._kernels._operations import kernel_impl

    return "torch" if kernel_impl() == "reference" else "auto"


@torch._dynamo.disable  # host-side builder / loader: Dynamo must not trace the bundle loads or launches (graph break)
def load_tile_csr_backend(required: bool = False) -> Any:
    """The CuTe DSL tile-CSR builder module (``_kernels/<arch>/tile_csr``) or None (no DSL / no CUDA device)."""
    with _TCSR_LOCK:
        mod = _TCSR_MOD.get("cute")
        if mod is None and "error" not in _TCSR_MOD:
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError("no CUDA device")
                from nvalchemi_models.models.chi._kernels._operations import (
                    cute_available,
                    require_bundle_arch,
                )

                if not cute_available():
                    raise RuntimeError("the CuTe DSL (cutlass.cute) does not import")
                require_bundle_arch(TILE_CSR_FILE)
                spec = importlib.util.spec_from_file_location(
                    "_chi_tile_csr", str(resolve_bundle_file(TILE_CSR_FILE))
                )
                loaded = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = loaded  # Dynamo imports fn.__module__ by name
                try:
                    spec.loader.exec_module(loaded)
                except BaseException:
                    sys.modules.pop(spec.name, None)
                    raise
                mod = _TCSR_MOD["cute"] = loaded
            except Exception as e:  # noqa: BLE001 -- no DSL / no GPU: the torch builder
                _TCSR_MOD["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    if mod is None and required:
        raise RuntimeError(
            f"tile-CSR mode cute: the CuTe DSL tile-CSR builder does not load ({_TCSR_MOD['error']})"
        )
    return mod


TILE_CSR_RECT_FILE = KERNELS_ROOT / "common" / "tile_csr" / "tile_csr_rect.py"


@torch._dynamo.disable  # host-side builder / loader: Dynamo must not trace the bundle loads or launches (graph break)
def load_tile_csr_rect_backend(required: bool = False) -> Any:
    """The CuTe DSL RECTANGULAR tile-CSR builder or None (no DSL / no CUDA device)."""
    with _TCSR_LOCK:
        mod = _TCSR_MOD.get("rect")
        if mod is None and "rect_error" not in _TCSR_MOD:
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError("no CUDA device")
                from nvalchemi_models.models.chi._kernels._operations import (
                    cute_available,
                    require_bundle_arch,
                )

                if not cute_available():
                    raise RuntimeError("the CuTe DSL (cutlass.cute) does not import")
                require_bundle_arch(
                    TILE_CSR_RECT_FILE
                )  # the declared archs of the rect entry (registry FLAT_BUNDLE_CAPS)
                spec = importlib.util.spec_from_file_location(
                    "_chi_tile_csr_rect", str(resolve_bundle_file(TILE_CSR_RECT_FILE))
                )
                loaded = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = loaded  # Dynamo imports fn.__module__ by name
                try:
                    spec.loader.exec_module(loaded)
                except BaseException:
                    sys.modules.pop(spec.name, None)
                    raise
                mod = _TCSR_MOD["rect"] = loaded
            except Exception as e:  # noqa: BLE001 -- no DSL / no GPU: the torch builder
                _TCSR_MOD["rect_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    if mod is None and required:
        raise RuntimeError(
            f"tile-CSR mode cute: the CuTe DSL rect tile-CSR builder does not load ({_TCSR_MOD['rect_error']})"
        )
    return mod


def _unpermute_cols(
    rowptr: torch.Tensor, cols: torch.Tensor, tr: int, tc: int, nrt: int, nbt: int
) -> torch.Tensor:
    """Map the kept column tile ids of a CSR built on the PERMUTED columns ``[row tiles | below tiles | above tiles]`` back to the original tile ids and re-sort each row's segment
    ascending (device-only, static shapes). ``cols`` is the PACKED CSR array (row ``r`` = ``cols[rowptr[r]:rowptr[r + 1]]``, the rest -1), NOT ``(TR, TC)``: the rows' entries are
    consecutive, so the sort key is ``(row of the entry, original id)`` over the packed prefix and the segments stay where they are."""
    j = torch.arange(tr * tc, device=cols.device)
    total = rowptr[-1].long()
    row = torch.searchsorted(rowptr[1:].long(), j, right=True)
    t = cols.long()
    orig = torch.where(t < nrt, t + nbt, torch.where(t < nrt + nbt, t - nrt, t))
    huge = (tr + 1) * (tc + 1)
    key = torch.where(j < total, row * (tc + 1) + orig, torch.full_like(orig, huge)).sort().values
    return torch.where(key == huge, torch.full_like(key, -1), key % (tc + 1)).to(torch.int32)


def rect_tile_csr_native(
    pos: torch.Tensor,
    amask: torch.Tensor,
    sid: torch.Tensor,
    dense_live: torch.Tensor,
    cutoff: float,
    n_rows: int,
    row_start: int = 0,
    tile: int = TILE,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``local_rect_tile_csr`` on the CuTe DSL kernel: ``(tile_rowptr (1, TR + 1), tile_cols (1, TR * TC))`` int32, bitwise the torch builder, or ``None`` (the caller falls back to
    torch) when the kernel does not load / the mode is ``torch`` / the layout is not one it takes.

    The kernel's rows are the FIRST ``n_rows`` columns. A row block starting at ``row_start > 0`` (a row chunk, or the owned block of the attention layout ``pad | below | owned | above``) is
    brought to the front by a tile-aligned column permutation ``[rows | below | above]``; the kept column tile ids it returns are mapped back to the original tile ids and re-sorted
    ascending per row (the pair SET is order-free, the output order is the torch builder's)."""
    mode = _tile_csr_mode()
    if mode == "torch" or tile != TILE or not pos.is_cuda:
        return None
    mod = load_tile_csr_rect_backend(required=mode == "cute")
    if mod is None:
        return None
    nc = int(pos.shape[0])
    if row_start and (row_start % tile or n_rows % tile):
        return None  # the tile-aligned permutation needs whole row tiles
    dev = pos.device
    am32 = amask.to(torch.int32)
    dl32 = (dense_live > 0).to(torch.int32)
    sid32 = sid.to(torch.int32)
    p32 = pos.to(torch.float32)
    if row_start:
        perm = torch.cat(
            [
                torch.arange(row_start, row_start + n_rows, device=dev),
                torch.arange(0, row_start, device=dev),
                torch.arange(row_start + n_rows, nc, device=dev),
            ]
        )
        p32, am32, dl32, sid32 = p32[perm], am32[perm], dl32[perm], sid32[perm]
    tr, tc = -(-n_rows // tile), -(-nc // tile)
    rowptr = torch.zeros(tr + 1, dtype=torch.int32, device=dev)
    cols = torch.full((tr * tc,), -1, dtype=torch.int32, device=dev)
    mod.run(
        p32.contiguous(),
        am32.contiguous(),
        sid32.contiguous(),
        dl32.contiguous(),
        float(cutoff),
        int(n_rows),
        rowptr,
        cols,
    )
    if row_start:
        cols = _unpermute_cols(rowptr, cols, tr, tc, n_rows // tile, row_start // tile)
    return rowptr[None], cols[None]


def rect_tile_csr_native_blocked(
    pos: torch.Tensor,
    amask: torch.Tensor,
    sid: torch.Tensor,
    dense_live: torch.Tensor,
    cutoff: float,
    n_rows: int,
    row_start: int = 0,
    tile: int = TILE,
    max_tc: int = 4096,
    max_entries: int = 1 << 28,
    _launch=None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """:func:`rect_tile_csr_native` for ANY column count: the installed kernel is bounded (``max_tc`` column tiles, ``TR * TC <= max_entries``), so a bigger problem is cut into
    (row block of whole tiles) x (column chunk of whole tiles) sub-problems, each ONE installed-kernel launch on ``[row-block tiles | chunk tiles]`` (dead columns pad a partial last
    tile); the kept sub-problem tile ids are mapped back to the original tile ids, the chunks' row-block self tiles are dropped (the first chunk of a row block owns them), and the
    entries are merged and sorted ascending per row. The output is the single-launch layout (``tile_rowptr (1, TR + 1)``, ``tile_cols (1, TR * TC)`` int32, -1 padded), bitwise the
    torch builder. ``None`` as :func:`rect_tile_csr_native` (no kernel / torch mode / not CUDA / row chunk not tile-aligned)."""
    nc = int(pos.shape[0])
    tr, tc = -(-n_rows // tile), -(-nc // tile)
    launch = (
        _launch or rect_tile_csr_native
    )  # _launch: a stand-in for the kernel (CPU tests of the block merge)
    if tc <= max_tc and tr * tc <= max_entries:
        return launch(pos, amask, sid, dense_live, cutoff, n_rows, row_start, tile)
    if row_start and (row_start % tile or n_rows % tile):
        return None
    if _launch is None:
        mode = _tile_csr_mode()
        if mode == "torch" or tile != TILE or not pos.is_cuda:
            return None
        if load_tile_csr_rect_backend(required=mode == "cute") is None:
            return None
    dev = pos.device
    pad = (
        tc * tile - nc
    )  # dead columns complete the last tile (amask 0 / dense_live 0: no box, no pair)

    def tiles_of(x, fill=0):
        x = (
            torch.cat([x, torch.full((pad, *x.shape[1:]), fill, dtype=x.dtype, device=dev)])
            if pad
            else x
        )
        return x.reshape(tc, tile, *x.shape[1:])

    p_t = tiles_of(pos.to(torch.float32))
    a_t = tiles_of(amask.to(torch.int32))
    s_t = tiles_of(sid.to(torch.int32))
    d_t = tiles_of((dense_live > 0).to(torch.int32))
    rt0 = row_start // tile
    rb = max(
        1, min(max_tc // 2, max_entries // max_tc)
    )  # row tiles per block; the chunk takes the rest of the tile budget
    cb = max(1, max_tc - rb)
    keys = []
    for b0 in range(0, tr, rb):
        tb = min(rb, tr - b0)
        rtiles = torch.arange(rt0 + b0, rt0 + b0 + tb, device=dev)
        n_b = min(n_rows - b0 * tile, tb * tile)
        mask = torch.ones(tc, dtype=torch.bool, device=dev)
        mask[rtiles] = False
        others = mask.nonzero().reshape(-1)
        chunks = [others[i : i + cb] for i in range(0, max(int(others.numel()), 1), cb)]
        for k, ch in enumerate(chunks):
            sub = torch.cat([rtiles, ch])
            nat = launch(
                p_t[sub].reshape(-1, 3),
                a_t[sub].reshape(-1),
                s_t[sub].reshape(-1),
                d_t[sub].reshape(-1),
                cutoff,
                n_b,
                0,
                tile,
            )
            if nat is None:
                return None
            rp, cl = nat[0][0], nat[1][0]
            tot = int(rp[-1])
            mapped = sub[cl[:tot].long()]
            row = (
                torch.repeat_interleave(
                    torch.arange(tb, device=dev), rp[1:] - rp[:-1], output_size=tot
                )
                + b0
            )
            if k:
                keep = (mapped < rtiles[0]) | (mapped > rtiles[-1])
                mapped, row = mapped[keep], row[keep]
            keys.append(row * tc + mapped)
    key = torch.cat(keys).sort().values
    total = int(key.numel())
    if total >= 2**31:
        raise RuntimeError(f"rect tile CSR: {total} entries do not fit int32")
    counts = torch.bincount(key // tc, minlength=tr)
    rowptr = torch.zeros(1, tr + 1, dtype=torch.int32, device=dev)
    rowptr[0, 1:] = counts.cumsum(0).to(torch.int32)
    cols = torch.full((1, tr * tc), -1, dtype=torch.int32, device=dev)
    cols[0, :total] = (key % tc).to(torch.int32)
    return rowptr, cols


@torch._dynamo.disable  # the CuTe launch (bundle load + JIT) is host code: a graph break, never traced; the torch builder below traces
def _tile_csr_cute(pos, amask, sid, dense_live, cutoff: float, tile: int, mode: str):
    """The CuTe DSL tile-CSR launch of :func:`build_tile_csr`, or None (the torch builder takes it)."""
    mod = load_tile_csr_backend(required=mode == "cute")
    if mod is not None and mod.supports(pos, amask, sid, dense_live, tile):
        return mod.tile_csr(pos.detach(), amask, sid, dense_live, float(cutoff), tile)
    if mode == "cute":
        raise RuntimeError(
            f"tile-CSR mode cute: the kernel does not take these inputs (pos {tuple(pos.shape)} {pos.dtype}, amask "
            f"{amask.dtype}, sid {sid.dtype}, dense_live {dense_live.dtype}, tile {tile})"
        )
    return None


def build_tile_csr_native(pos, amask, sid, dense_live, cutoff: float, tile: int = TILE):
    """The CuTe DSL dense builder for :func:`nvalchemi_models.models.chi._geometry.tiles.csr.build_tile_csr`: the ``kernel_impl`` / tile-CSR mode decide, ``None`` = the caller runs the torch pass."""
    mode = _tile_csr_mode()
    if mode == "torch":
        return None
    return _tile_csr_cute(pos, amask, sid, dense_live, cutoff, tile, mode)
