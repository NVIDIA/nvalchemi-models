# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``preprocess.cell_geometry`` -- the per-step cell glue -- as ONE CuTe DSL launch."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32, Int64, Uint8, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

__all__ = ["S_MAX", "SINGULAR_TOL", "available", "cell_geometry", "run", "supports"]

NT = 256
S_MAX = 512
ROW = 22
SINGULAR_TOL = 1e-6
RN = cute.math.RoundingMode.NEAREST_EVEN


@cute.jit
def _mul(x: Float64, y: Float64) -> Float64:
    return cute.math.mul(x, y, rounding=RN)


@cute.jit
def _add(x: Float64, y: Float64) -> Float64:
    return cute.math.add(x, y, rounding=RN)


@cute.jit
def _load_cell(mCell, mPbc, mSrc, raw, s, B, MODE: cutlass.Constexpr):
    """Sample ``s``'s cell (fp32, row-major)."""
    if const_expr(MODE == 0):
        for e in cutlass.range_constexpr(9):
            raw[e] = mCell[s, e]
    else:
        if s < B:
            for i in cutlass.range_constexpr(3):
                m = Float32(0.0)
                if const_expr(MODE == 2):
                    if mPbc[s, i] != Uint8(0):
                        m = Float32(1.0)
                for j in cutlass.range_constexpr(3):
                    v = mSrc[s, 3 * i + j]
                    if const_expr(MODE == 2):
                        f = Float32(0.0)
                        if const_expr(i == j):
                            if m == Float32(0.0):
                                f = Float32(300.0)
                        v = cute.math.add(f, cute.math.mul(v, m, rounding=RN), rounding=RN)
                    raw[3 * i + j] = v
        else:
            for e in cutlass.range_constexpr(9):
                raw[e] = mCell[s, e]


@cute.kernel
def _cell_kernel(
    mCell: cute.Tensor,
    mPbc: cute.Tensor,
    mSid: cute.Tensor,
    mRegCell: cute.Tensor,
    mRegPbc: cute.Tensor,
    mCellPa: cute.Tensor,
    mInvPa: cute.Tensor,
    mPbcPa: cute.Tensor,
    mSrc: cute.Tensor,
    S: Int32,
    A: Int32,
    B: Int32,
    MODE: cutlass.Constexpr,
):
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    sTab = smem.allocate_tensor(
        Float32, cute.make_layout((S_MAX, ROW), stride=(ROW, 1)), byte_alignment=16
    )

    tol = Float64(SINGULAR_TOL)
    for s in cutlass.range(tid, S, NT):
        raw = cute.make_rmem_tensor(cute.make_layout(9), Float32)
        _load_cell(mCell, mPbc, mSrc, raw, s, B, MODE)
        c = cute.make_rmem_tensor(cute.make_layout(9), Float64)
        for e in cutlass.range_constexpr(9):
            c[e] = Float64(raw[e])
        adj = cute.make_rmem_tensor(cute.make_layout(9), Float64)
        for r in cutlass.range_constexpr(3):
            u = (r + 1) % 3
            v = (r + 2) % 3
            for k in cutlass.range_constexpr(3):
                k1 = (k + 1) % 3
                k2 = (k + 2) % 3
                adj[3 * r + k] = _mul(c[3 * u + k1], c[3 * v + k2]) - _mul(
                    c[3 * u + k2], c[3 * v + k1]
                )
        det = _add(_add(_mul(c[0], adj[0]), _mul(c[1], adj[1])), _mul(c[2], adj[2]))
        nrm = cute.make_rmem_tensor(cute.make_layout(3), Float64)
        for r in cutlass.range_constexpr(3):
            n2 = _add(
                _add(_mul(c[3 * r], c[3 * r]), _mul(c[3 * r + 1], c[3 * r + 1])),
                _mul(c[3 * r + 2], c[3 * r + 2]),
            )
            nrm[r] = cute.math.sqrt(n2, rounding=RN)
        scale = _mul(_mul(nrm[0], nrm[1]), nrm[2])
        if scale < tol:
            scale = tol
        ad = det
        if ad < Float64(0.0):
            ad = -ad
        singular = cute.math.div(ad, scale, rounding=RN) < tol
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                eye = Float32(0.0)
                if const_expr(i == j):
                    eye = Float32(1.0)
                cv = raw[3 * i + j]
                iv = Float32(cute.math.div(adj[3 * j + i], det, rounding=RN))
                if singular:
                    cv = eye
                    iv = eye
                sTab[s, 3 * i + j] = cv
                sTab[s, 9 + 3 * i + j] = iv
                if bid == 0:
                    mRegCell[s, 3 * i + j] = cv
                    if const_expr(MODE != 0):
                        if s < B:
                            mCell[s, 3 * i + j] = raw[3 * i + j]
        for k in cutlass.range_constexpr(3):
            pb = mPbc[s, k]
            if singular:
                pb = Uint8(0)
            pf = Float32(0.0)
            if pb != Uint8(0):
                pf = Float32(1.0)
            sTab[s, 18 + k] = pf
            if bid == 0:
                mRegPbc[s, k] = pb
    cute.arch.sync_threads()

    i = bid * NT + tid
    if i < A:
        s = Int32(mSid[i])
        if s >= Int32(0) and s < S:
            for e in cutlass.range_constexpr(9):
                mCellPa[i, e] = sTab[s, e]
                mInvPa[i, e] = sTab[s, 9 + e]
            for k in cutlass.range_constexpr(3):
                mPbcPa[i, k] = sTab[s, 18 + k]
        else:
            for e in cutlass.range_constexpr(9):
                one = Float32(0.0)
                if const_expr(e % 4 == 0):
                    one = Float32(1.0)
                mCellPa[i, e] = one
                mInvPa[i, e] = one
            for k in cutlass.range_constexpr(3):
                mPbcPa[i, k] = Float32(0.0)


@cute.kernel
def _table_kernel(
    mCell: cute.Tensor,
    mPbc: cute.Tensor,
    mRegCell: cute.Tensor,
    mRegPbc: cute.Tensor,
    mTab: cute.Tensor,
    mSrc: cute.Tensor,
    S: Int32,
    B: Int32,
    MODE: cutlass.Constexpr,
):
    """Many-sample path (S > S_MAX): one thread per sample builds the SAME fp64 per-sample tables as the shared-memory kernel, into global memory (``S x 22`` fp32, L2 resident for the gather) and writes ``reg_cell`` / ``reg_pbc`` directly."""
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    s = bid * NT + tid
    tol = Float64(SINGULAR_TOL)
    if s < S:
        raw = cute.make_rmem_tensor(cute.make_layout(9), Float32)
        _load_cell(mCell, mPbc, mSrc, raw, s, B, MODE)
        c = cute.make_rmem_tensor(cute.make_layout(9), Float64)
        for e in cutlass.range_constexpr(9):
            c[e] = Float64(raw[e])
        adj = cute.make_rmem_tensor(cute.make_layout(9), Float64)
        for r in cutlass.range_constexpr(3):
            u = (r + 1) % 3
            v = (r + 2) % 3
            for k in cutlass.range_constexpr(3):
                k1 = (k + 1) % 3
                k2 = (k + 2) % 3
                adj[3 * r + k] = _mul(c[3 * u + k1], c[3 * v + k2]) - _mul(
                    c[3 * u + k2], c[3 * v + k1]
                )
        det = _add(_add(_mul(c[0], adj[0]), _mul(c[1], adj[1])), _mul(c[2], adj[2]))
        nrm = cute.make_rmem_tensor(cute.make_layout(3), Float64)
        for r in cutlass.range_constexpr(3):
            n2 = _add(
                _add(_mul(c[3 * r], c[3 * r]), _mul(c[3 * r + 1], c[3 * r + 1])),
                _mul(c[3 * r + 2], c[3 * r + 2]),
            )
            nrm[r] = cute.math.sqrt(n2, rounding=RN)
        scale = _mul(_mul(nrm[0], nrm[1]), nrm[2])
        if scale < tol:
            scale = tol
        ad = det
        if ad < Float64(0.0):
            ad = -ad
        singular = cute.math.div(ad, scale, rounding=RN) < tol
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                eye = Float32(0.0)
                if const_expr(i == j):
                    eye = Float32(1.0)
                cv = raw[3 * i + j]
                iv = Float32(cute.math.div(adj[3 * j + i], det, rounding=RN))
                if singular:
                    cv = eye
                    iv = eye
                mTab[s * ROW + 3 * i + j] = cv
                mTab[s * ROW + 9 + 3 * i + j] = iv
                mRegCell[s, 3 * i + j] = cv
                if const_expr(MODE != 0):
                    if s < B:
                        mCell[s, 3 * i + j] = raw[3 * i + j]
        for k in cutlass.range_constexpr(3):
            pb = mPbc[s, k]
            if singular:
                pb = Uint8(0)
            pf = Float32(0.0)
            if pb != Uint8(0):
                pf = Float32(1.0)
            mTab[s * ROW + 18 + k] = pf
            mRegPbc[s, k] = pb


@cute.kernel
def _gather_kernel(
    mSid: cute.Tensor,
    mTab: cute.Tensor,
    mCellPa: cute.Tensor,
    mInvPa: cute.Tensor,
    mPbcPa: cute.Tensor,
    S: Int32,
    A: Int32,
):
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * NT + tid
    if i < A:
        s = Int32(mSid[i])
        if s >= Int32(0) and s < S:
            for e in cutlass.range_constexpr(9):
                mCellPa[i, e] = mTab[s * ROW + e]
                mInvPa[i, e] = mTab[s * ROW + 9 + e]
            for k in cutlass.range_constexpr(3):
                mPbcPa[i, k] = mTab[s * ROW + 18 + k]
        else:
            for e in cutlass.range_constexpr(9):
                one = Float32(0.0)
                if const_expr(e % 4 == 0):
                    one = Float32(1.0)
                mCellPa[i, e] = one
                mInvPa[i, e] = one
            for k in cutlass.range_constexpr(3):
                mPbcPa[i, k] = Float32(0.0)


@cute.jit
def _host_many(
    mCell,
    mPbc,
    mSid,
    mRegCell,
    mRegPbc,
    mCellPa,
    mInvPa,
    mPbcPa,
    mTab,
    mSrc,
    S: Int32,
    A: Int32,
    B: Int32,
    GS: Int32,
    GA: Int32,
    stream,
    MODE: cutlass.Constexpr,
):
    _table_kernel(mCell, mPbc, mRegCell, mRegPbc, mTab, mSrc, S, B, MODE).launch(
        grid=[GS, 1, 1], block=[NT, 1, 1], stream=stream
    )
    _gather_kernel(mSid, mTab, mCellPa, mInvPa, mPbcPa, S, A).launch(
        grid=[GA, 1, 1], block=[NT, 1, 1], stream=stream
    )


@cute.jit
def _host(
    mCell, mPbc, mSid, mRegCell, mRegPbc, mCellPa, mInvPa, mPbcPa, mSrc, S: Int32, A: Int32, B: Int32, G: Int32, stream,
    MODE: cutlass.Constexpr,
):  # fmt: skip
    _cell_kernel(
        mCell, mPbc, mSid, mRegCell, mRegPbc, mCellPa, mInvPa, mPbcPa, mSrc, S, A, B, MODE
    ).launch(grid=[G, 1, 1], block=[NT, 1, 1], stream=stream)


_CACHE: dict = {}


def _compiled(mode: int = 0):
    fn = _CACHE.get(("fn", mode))
    if fn is None:
        s, a, b = cute.sym_int(), cute.sym_int(), cute.sym_int()
        fcell = make_fake_tensor(Float32, (s, 9), stride=(9, 1), assumed_align=4)
        fpbc = make_fake_tensor(Uint8, (s, 3), stride=(3, 1), assumed_align=1)
        fsid = make_fake_tensor(Int64, (a,), stride=(1,), assumed_align=8)
        freg = make_fake_tensor(Float32, (s, 9), stride=(9, 1), assumed_align=4)
        frpbc = make_fake_tensor(Uint8, (s, 3), stride=(3, 1), assumed_align=1)
        fcpa = make_fake_tensor(Float32, (a, 9), stride=(9, 1), assumed_align=4)
        fipa = make_fake_tensor(Float32, (a, 9), stride=(9, 1), assumed_align=4)
        fppa = make_fake_tensor(Float32, (a, 3), stride=(3, 1), assumed_align=4)
        fsrc = make_fake_tensor(Float32, (b, 9), stride=(9, 1), assumed_align=4)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _host, fcell, fpbc, fsid, freg, frpbc, fcpa, fipa, fppa, fsrc, Int32(1), Int32(1), Int32(1), Int32(1), stream, mode,
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE[("fn", mode)] = fn
    return fn


def _compiled_many(mode: int = 0):
    fn = _CACHE.get(("many", mode))
    if fn is None:
        s, a, t, b = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        fcell = make_fake_tensor(Float32, (s, 9), stride=(9, 1), assumed_align=4)
        fpbc = make_fake_tensor(Uint8, (s, 3), stride=(3, 1), assumed_align=1)
        fsid = make_fake_tensor(Int64, (a,), stride=(1,), assumed_align=8)
        freg = make_fake_tensor(Float32, (s, 9), stride=(9, 1), assumed_align=4)
        frpbc = make_fake_tensor(Uint8, (s, 3), stride=(3, 1), assumed_align=1)
        fcpa = make_fake_tensor(Float32, (a, 9), stride=(9, 1), assumed_align=4)
        fipa = make_fake_tensor(Float32, (a, 9), stride=(9, 1), assumed_align=4)
        fppa = make_fake_tensor(Float32, (a, 3), stride=(3, 1), assumed_align=4)
        ftab = make_fake_tensor(Float32, (t,), stride=(1,), assumed_align=4)
        fsrc = make_fake_tensor(Float32, (b, 9), stride=(9, 1), assumed_align=4)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _host_many, fcell, fpbc, fsid, freg, frpbc, fcpa, fipa, fppa, ftab, fsrc, Int32(1), Int32(1), Int32(1), Int32(1),
            Int32(1), stream, mode, options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE[("many", mode)] = fn
    return fn


def available() -> bool:
    """The DSL imported (this module did) and a CUDA device is present."""
    return torch.cuda.is_available()


def supports(cell: torch.Tensor, pbc: torch.Tensor, sample_id: torch.Tensor) -> bool:
    """Whether :func:`cell_geometry` takes these inputs (else the caller runs the torch path)."""
    if cell.dim() != 3 or not cell.is_cuda:
        return False
    s = int(cell.shape[0])
    return (
        cell.dtype == torch.float32
        and tuple(cell.shape) == (s, 3, 3)
        and pbc.dtype == torch.bool
        and tuple(pbc.shape) == (s, 3)
        and sample_id.dtype == torch.int64
        and pbc.is_cuda
        and sample_id.is_cuda
        and 0 < s
        and sample_id.numel() * 9 < 2**31
    )


def run(
    cell,
    pbc,
    sid,
    reg_cell,
    reg_pbc,
    cell_pa,
    inv_pa,
    pbc_pa,
    tab=None,
    src_cell=None,
    src_mode: int = 0,
) -> None:
    """Destination-passing entry (flat shapes in the module docstring; every tensor contiguous)."""
    s, a = int(cell.shape[0]), int(sid.shape[0])
    mode = int(src_mode) if src_cell is not None else 0
    if mode not in (0, 1, 2):
        raise ValueError(f"cell_geometry: src_mode {src_mode} not in (0, 1, 2)")
    src = src_cell if mode else cell
    b = int(src.shape[0]) if mode else 0
    if mode and (
        src.dtype != torch.float32
        or not src.is_contiguous()
        or tuple(src.shape[1:]) != (9,)
        or b > s
    ):
        raise ValueError(
            f"cell_geometry: src_cell must be (B <= S, 9) contiguous fp32, got {tuple(src.shape)} {src.dtype}"
        )
    if s > S_MAX:
        if tab is None or int(tab.numel()) < s * ROW:
            raise ValueError(
                f"cell_geometry: S={s} > S_MAX={S_MAX} needs a tab scratch of {s * ROW} fp32"
            )
        _compiled_many(mode)(
            cell,
            pbc,
            sid,
            reg_cell,
            reg_pbc,
            cell_pa,
            inv_pa,
            pbc_pa,
            tab,
            src,
            s,
            a,
            b,
            max(1, (s + NT - 1) // NT),
            max(1, (a + NT - 1) // NT),
        )
        return
    _compiled(mode)(
        cell,
        pbc,
        sid,
        reg_cell,
        reg_pbc,
        cell_pa,
        inv_pa,
        pbc_pa,
        src,
        s,
        a,
        b,
        max(1, (a + NT - 1) // NT),
    )


def cell_geometry(cell: torch.Tensor, pbc: torch.Tensor, sample_id: torch.Tensor):
    """Allocating wrapper: ``cell (S, 3, 3)`` fp32, ``pbc (S, 3)`` bool, ``sample_id (P, N)`` int64 -> ``(reg_cell (S, 3, 3), reg_pbc (S, 3) bool, cell_pa (P, N, 3, 3), inv_pa (P, N, 3, 3), pbc_pa (P, N, 3))``."""
    if not supports(cell, pbc, sample_id):
        raise ValueError(
            f"cell_geometry: unsupported inputs (cell {tuple(cell.shape)} {cell.dtype}, pbc {pbc.dtype}, sample_id "
            f"{sample_id.dtype}; see supports())"
        )
    s = int(cell.shape[0])
    lead = tuple(sample_id.shape)
    a = int(sample_id.numel())
    dev = cell.device
    reg_cell = torch.empty((s, 3, 3), dtype=torch.float32, device=dev)
    reg_pbc = torch.empty((s, 3), dtype=torch.bool, device=dev)
    cell_pa = torch.empty((*lead, 3, 3), dtype=torch.float32, device=dev)
    inv_pa = torch.empty((*lead, 3, 3), dtype=torch.float32, device=dev)
    pbc_pa = torch.empty((*lead, 3), dtype=torch.float32, device=dev)
    run(
        cell.contiguous().view(s, 9), pbc.contiguous().view(torch.uint8), sample_id.contiguous().view(a),
        reg_cell.view(s, 9), reg_pbc.view(torch.uint8), cell_pa.view(a, 9), inv_pa.view(a, 9), pbc_pa.view(a, 3),
        tab=torch.empty(s * ROW, dtype=torch.float32, device=dev) if s > S_MAX else None,
    )  # fmt: skip
    return reg_cell, reg_pbc, cell_pa, inv_pa, pbc_pa
