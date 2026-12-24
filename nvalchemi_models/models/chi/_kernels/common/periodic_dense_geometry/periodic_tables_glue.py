# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``periodic_tables_glue`` --"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32, Uint8, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

__all__ = ["available", "grad_finish", "post", "prep", "stress_finish"]

NT = 256
RN = cute.math.RoundingMode.NEAREST_EVEN


@cute.jit
def _mul(x: Float64, y: Float64) -> Float64:
    return cute.math.mul(x, y, rounding=RN)


@cute.jit
def _add(x: Float64, y: Float64) -> Float64:
    return cute.math.add(x, y, rounding=RN)


@cute.kernel
def _prep_kernel(
    mPos: cute.Tensor,
    mCell: cute.Tensor,
    mPbc: cute.Tensor,
    mSid: cute.Tensor,
    mPosOut: cute.Tensor,
    mCellPa: cute.Tensor,
    mInvPa: cute.Tensor,
    mPbcPa: cute.Tensor,
    mAm: cute.Tensor,
    mSidOut: cute.Tensor,
    A: Int32,
    mZi: cute.Tensor,
    NZI: Int32,
    mZf: cute.Tensor,
    NZF: Int32,
    WRAP: cutlass.Constexpr,
):
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * NT + tid
    if i == 0:
        for e in cutlass.range(NZI):
            mZi[e] = Int32(0)
        for e in cutlass.range(NZF):
            mZf[e] = Float32(0.0)
    if i < A:
        c = cute.make_rmem_tensor(cute.make_layout(9), Float64)
        for e in cutlass.range_constexpr(9):
            c[e] = Float64(mCell[e])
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
        for ii in cutlass.range_constexpr(3):
            for jj in cutlass.range_constexpr(3):
                mCellPa[9 * i + 3 * ii + jj] = mCell[3 * ii + jj]
                mInvPa[9 * i + 3 * ii + jj] = Float32(
                    cute.math.div(adj[3 * jj + ii], det, rounding=RN)
                )
        for k in cutlass.range_constexpr(3):
            pf = Float32(0.0)
            if mPbc[k] != Uint8(0):
                pf = Float32(1.0)
            mPbcPa[3 * i + k] = pf
            if const_expr(not WRAP):
                mPosOut[3 * i + k] = mPos[3 * i + k]
        if const_expr(WRAP):
            sh = cute.make_rmem_tensor(cute.make_layout(3), Float32)
            for k in cutlass.range_constexpr(3):
                fk = Float32(0.0)
                for jj in cutlass.range_constexpr(3):
                    fk = fk + mPos[3 * i + jj] * Float32(
                        cute.math.div(adj[3 * k + jj], det, rounding=RN)
                    )
                nk = Float32(0.0)
                if mPbc[k] != Uint8(0):
                    nk = cute.math.floor(fk)
                sh[k] = nk
            for m in cutlass.range_constexpr(3):
                pm = Float32(0.0)
                for k in cutlass.range_constexpr(3):
                    pm = pm + sh[k] * mCell[3 * k + m]
                mPosOut[3 * i + m] = mPos[3 * i + m] - pm
        s = mSid[i]
        mSidOut[i] = s
        am = Int32(0)
        if s >= Int32(0):
            am = Int32(1)
        mAm[i] = am


@cute.jit
def _host_prep(mPos, mCell, mPbc, mSid, mPosOut, mCellPa, mInvPa, mPbcPa, mAm, mSidOut, A: Int32, GR: Int32, mZi, NZI: Int32, mZf,
               NZF: Int32, stream, WRAP: cutlass.Constexpr):  # fmt: skip
    _prep_kernel(
        mPos,
        mCell,
        mPbc,
        mSid,
        mPosOut,
        mCellPa,
        mInvPa,
        mPbcPa,
        mAm,
        mSidOut,
        A,
        mZi,
        NZI,
        mZf,
        NZF,
        WRAP,
    ).launch(grid=[GR, 1, 1], block=[NT, 1, 1], stream=stream)


@cute.kernel
def _stress_kernel(mS: cute.Tensor, mVir: cute.Tensor, mCell: cute.Tensor, mOut: cute.Tensor):
    """``out = stress + Voigt(0.5 (vir + vir^T)) / |det cell|`` (Voigt xx, yy, zz, yz, xz, xy; one thread, fp32 like the torch glue)."""
    tid, _, _ = cute.arch.thread_idx()
    if tid == 0:
        c = cute.make_rmem_tensor(cute.make_layout(9), Float32)
        for e in cutlass.range_constexpr(9):
            c[e] = mCell[e]
        det = (
            c[0] * (c[4] * c[8] - c[5] * c[7])
            + c[1] * (c[5] * c[6] - c[3] * c[8])
            + c[2] * (c[3] * c[7] - c[4] * c[6])
        )
        vol = cute.arch.fmax(det, -det)
        vol = cute.arch.fmax(vol, Float32(1e-12))
        for j in cutlass.range_constexpr(6):
            r = (0, 1, 2, 1, 0, 0)[j]
            q = (0, 1, 2, 2, 2, 1)[j]
            v = Float32(0.5) * (mVir[3 * r + q] + mVir[3 * q + r])
            mOut[j] = mS[j] + v / vol


@cute.kernel
def _finish_kernel(mDp: cute.Tensor, mF: cute.Tensor, NF: Int32, mVe: cute.Tensor, mVir: cute.Tensor, mCell: cute.Tensor, mOut: cute.Tensor,
                   HAS_S: cutlass.Constexpr):  # fmt: skip
    """``forces[:NF] = -dpos[:NF]`` (flat) and, with ``HAS_S``, ``stress = (Voigt(vir_emb) + Voigt(0.5 (vir + vir^T))) / |det cell|`` (the gradient step's raw embedding virial + the table route's strain virial; fp32, the torch glue's arithmetic)."""
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * NT + tid
    if i < NF:
        mF[i] = -mDp[i]
    if const_expr(HAS_S):
        if i == 0:
            c = cute.make_rmem_tensor(cute.make_layout(9), Float32)
            for e in cutlass.range_constexpr(9):
                c[e] = mCell[e]
            det = (
                c[0] * (c[4] * c[8] - c[5] * c[7])
                + c[1] * (c[5] * c[6] - c[3] * c[8])
                + c[2] * (c[3] * c[7] - c[4] * c[6])
            )
            vol = cute.arch.fmax(cute.arch.fmax(det, -det), Float32(1e-12))
            for j in cutlass.range_constexpr(6):
                r = (0, 1, 2, 1, 0, 0)[j]
                q = (0, 1, 2, 2, 2, 1)[j]
                mOut[j] = (
                    mVe[3 * r + q] / vol + Float32(0.5) * (mVir[3 * r + q] + mVir[3 * q + r]) / vol
                )


@cute.jit
def _host_finish(
    mDp, mF, NF: Int32, mVe, mVir, mCell, mOut, GR: Int32, stream, HAS_S: cutlass.Constexpr
):
    _finish_kernel(mDp, mF, NF, mVe, mVir, mCell, mOut, HAS_S).launch(
        grid=[GR, 1, 1], block=[NT, 1, 1], stream=stream
    )


@cute.jit
def _host_stress(mS, mVir, mCell, mOut, stream):
    _stress_kernel(mS, mVir, mCell, mOut).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)


@cute.kernel
def _post_kernel(
    mDp: cute.Tensor,
    mDc: cute.Tensor,
    mAcc: cute.Tensor,
    mCell: cute.Tensor,
    mVir: cute.Tensor,
    N: Int32,
    HAS_VIR: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    sRed = smem.allocate_tensor(
        Float64, cute.make_layout((NT, 9), stride=(9, 1)), byte_alignment=16
    )
    for e in cutlass.range(tid, N * 3, NT):
        mAcc[e] = mAcc[e] + mDp[e]
    if const_expr(HAS_VIR):
        part = cute.make_rmem_tensor(cute.make_layout(9), Float64)
        for e in cutlass.range_constexpr(9):
            part[e] = Float64(0.0)
        for a in cutlass.range(tid, N, NT):
            for e in cutlass.range_constexpr(9):
                part[e] = _add(part[e], Float64(mDc[9 * a + e]))
        for e in cutlass.range_constexpr(9):
            sRed[tid, e] = part[e]
        cute.arch.sync_threads()
        for st in cutlass.range_constexpr(8):
            stride = NT >> (st + 1)
            if tid < stride:
                for e in cutlass.range_constexpr(9):
                    sRed[tid, e] = _add(sRed[tid, e], sRed[tid + stride, e])
            cute.arch.sync_threads()
        if tid < 9:
            r = tid // 3
            cc = tid - r * 3
            acc = Float64(0.0)
            for k in cutlass.range_constexpr(3):
                acc = _add(acc, _mul(Float64(mCell[3 * k + r]), sRed[0, 3 * k + cc]))
            mVir[tid] = Float32(Float64(mVir[tid]) + acc)


@cute.jit
def _host_post(mDp, mDc, mAcc, mCell, mVir, N: Int32, stream, HAS_VIR: cutlass.Constexpr):
    _post_kernel(mDp, mDc, mAcc, mCell, mVir, N, HAS_VIR).launch(
        grid=[1, 1, 1], block=[NT, 1, 1], stream=stream
    )


_CACHE: dict = {}


def _flat(dtype, align):
    return make_fake_tensor(dtype, (cute.sym_int(),), stride=(1,), assumed_align=align)


def available() -> bool:
    return torch.cuda.is_available()


def _prep_fn(wrap: bool = False):
    key = ("prep", bool(wrap))
    fn = _CACHE.get(key)
    if fn is None:
        fn = _CACHE[key] = cute.compile(
            _host_prep,
            _flat(Float32, 4), _flat(Float32, 4), _flat(Uint8, 1), _flat(Int32, 4), _flat(Float32, 4), _flat(Float32, 4),
            _flat(Float32, 4), _flat(Float32, 4), _flat(Int32, 4), _flat(Int32, 4),
            Int32(1), Int32(1), _flat(Int32, 4), Int32(0), _flat(Float32, 4), Int32(0), make_fake_stream(use_tvm_ffi_env_stream=True),
            bool(wrap), options="--enable-tvm-ffi",
        )  # fmt: skip
    return fn


_DUMMY: dict = {}


def _dummy(dtype, dev):
    k = (dtype, str(dev))
    t = _DUMMY.get(k)
    if t is None:
        t = _DUMMY[k] = torch.zeros(1, dtype=dtype, device=dev)
    return t


def prep(
    pos,
    cell,
    pbc_u8,
    sid,
    pos_out,
    cell_pa,
    inv_pa,
    pbc_pa,
    amask,
    sid_out,
    *,
    wrap=False,
    zero_i32=None,
    zero_f32=None,
) -> None:
    """See the module docstring."""
    a = int(sid.numel())
    dev = pos.device
    zi = zero_i32 if zero_i32 is not None else _dummy(torch.int32, dev)
    zf = zero_f32 if zero_f32 is not None else _dummy(torch.float32, dev)
    _prep_fn(wrap)(
        pos.reshape(-1), cell.reshape(-1), pbc_u8.reshape(-1), sid.reshape(-1), pos_out.reshape(-1), cell_pa.reshape(-1),
        inv_pa.reshape(-1), pbc_pa.reshape(-1), amask.reshape(-1), sid_out.reshape(-1), a, max(1, (a + NT - 1) // NT),
        zi.reshape(-1), int(zero_i32.numel()) if zero_i32 is not None else 0, zf.reshape(-1),
        int(zero_f32.numel()) if zero_f32 is not None else 0,
    )  # fmt: skip


def grad_finish(dpos, n, forces_out, vir_emb, virial, cell, stress_out) -> None:
    """ONE launch (the captured table step's output tail): ``forces_out[:n] = -dpos[:n]`` and, when ``vir_emb`` is given, ``stress_out (6,) = (Voigt(vir_emb) + Voigt(0.5 (virial + virial^T))) / |det cell|`` (Voigt xx, yy, zz, yz, xz, xy)."""
    has_s = vir_emb is not None
    key = ("finish", has_s)
    fn = _CACHE.get(key)
    if fn is None:
        fn = _CACHE[key] = cute.compile(
            _host_finish, _flat(Float32, 4), _flat(Float32, 4), Int32(1), _flat(Float32, 4), _flat(Float32, 4), _flat(Float32, 4),
            _flat(Float32, 4), Int32(1), make_fake_stream(use_tvm_ffi_env_stream=True), has_s, options="--enable-tvm-ffi",
        )  # fmt: skip
    nf = 3 * int(n)
    ve = vir_emb if has_s else dpos
    vr, cl, so = (virial, cell, stress_out) if has_s else (dpos, dpos, dpos)
    fn(
        dpos.reshape(-1),
        forces_out.reshape(-1),
        nf,
        ve.reshape(-1),
        vr.reshape(-1),
        cl.reshape(-1),
        so.reshape(-1),
        max(1, (nf + NT - 1) // NT),
    )


def stress_finish(stress, virial, cell, out) -> None:
    """``out (6,) = stress (6,) + Voigt(0.5 (virial + virial^T)) / |det cell|`` (fp32, Voigt xx, yy, zz, yz, xz, xy), ONE launch (the captured table step's stress glue)."""
    fn = _CACHE.get("stress")
    if fn is None:
        fn = _CACHE["stress"] = cute.compile(
            _host_stress, _flat(Float32, 4), _flat(Float32, 4), _flat(Float32, 4), _flat(Float32, 4),
            make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi",
        )  # fmt: skip
    fn(stress.reshape(-1), virial.reshape(-1), cell.reshape(-1), out.reshape(-1))


def _post_fn(has_vir: bool):
    key = ("post", has_vir)
    fn = _CACHE.get(key)
    if fn is None:
        fn = _CACHE[key] = cute.compile(
            _host_post,
            _flat(Float32, 4), _flat(Float32, 4), _flat(Float32, 4), _flat(Float32, 4), _flat(Float32, 4),
            Int32(1), make_fake_stream(use_tvm_ffi_env_stream=True), has_vir,
            options="--enable-tvm-ffi",
        )  # fmt: skip
    return fn


def post(dpos_t, dcell_t, dpos_acc, cell, virial=None) -> None:
    """``dpos_acc[:n] += dpos_t`` and (``virial`` given) ``virial += cell^T @ dcell_t.sum(0)`` in ONE CTA (deterministic)."""
    n = int(dpos_t.shape[0])
    has_vir = virial is not None
    vir = virial if has_vir else dpos_t
    _post_fn(has_vir)(
        dpos_t.reshape(-1),
        dcell_t.reshape(-1),
        dpos_acc.reshape(-1),
        cell.reshape(-1),
        vir.reshape(-1),
        n,
    )
