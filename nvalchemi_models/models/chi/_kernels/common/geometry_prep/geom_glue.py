# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``geom_glue`` -- the torch glue of the release ``geom_prep`` chain as two CuTe DSL launches (one per stage) (hand-written, bundle style)."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32, Int64, Uint8, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

__all__ = ["atoms", "available", "finish", "overflow", "owned"]

NT = 256


@cute.jit
def _atoms_body(
    mSid: cute.Tensor,
    mDs: cute.Tensor,
    mPos: cute.Tensor,
    mHeadTab: cute.Tensor,
    mGrpTab: cute.Tensor,
    mAm8: cute.Tensor,
    mAm32: cute.Tensor,
    mSid32: cute.Tensor,
    mSid64: cute.Tensor,
    mPosOut: cute.Tensor,
    mHm: cute.Tensor,
    mHmM: cute.Tensor,
    mGm: cute.Tensor,
    mDl: cute.Tensor,
    mFlag: cute.Tensor,
    mCharge: cute.Tensor,
    mSpin: cute.Tensor,
    mDsid: cute.Tensor,
    mAtomf: cute.Tensor,
    mZ: cute.Tensor,
    mZm: cute.Tensor,
    mDs32: cute.Tensor,
    S: Int32,
    A: Int32,
    H: Int32,
    G: Int32,
    DF: Int32,
    NF: Int32,
    i: Int32,
    mSrc: cute.Tensor,
    mP2f: cute.Tensor,
    USE_SRC: cutlass.Constexpr,
):
    if i < NF:
        mFlag[i] = Int32(0)
    if i < S:
        mDs32[i] = Int32(mDs[i])
    if i < A:
        s = Int64(mSid[i])
        am = Int32(0)
        ds = Int32(0)
        if s >= Int64(0):
            am = Int32(1)
            if s < Int64(S):
                ds = Int32(mDs[Int32(s)])
        mAm8[i] = Uint8(am)
        mAm32[i] = am
        mDsid[i] = Int64(ds)
        mZm[i] = Int64(mZ[i]) * Int64(am)
        cv = Float32(0.0)
        sv = Float32(0.0)
        if s >= Int64(0):
            if s < Int64(S):
                cv = mCharge[Int32(s)]
                sv = mSpin[Int32(s)]
        else:
            cv = mCharge[0]
            sv = mSpin[0]
        mAtomf[i] = cv * Float32(am)
        mAtomf[A + i] = sv * Float32(am)
        mSid32[i] = Int32(s)
        mSid64[i] = s
        if const_expr(USE_SRC):
            j = mP2f[i]
            for e in cutlass.range_constexpr(3):
                pv = mPos[i * 3 + e]
                if j >= Int32(0):
                    pv = mSrc[j * 3 + e]
                mPos[i * 3 + e] = pv
                mPosOut[i * 3 + e] = pv
        else:
            for e in cutlass.range_constexpr(3):
                pv = mPos[i * 3 + e]
                mPosOut[i * 3 + e] = pv
        dl = Int32(0)
        for h in cutlass.range(H):
            v = mHeadTab[ds * H + h]
            mHm[i * H + h] = v
            vm = v
            if am == Int32(0):
                vm = Float32(0.0)
            mHmM[i * H + h] = vm
            if h >= DF:
                if v > Float32(0.0):
                    dl = Int32(1)
        for g in cutlass.range(G):
            v = mGrpTab[ds * G + g]
            if am == Int32(0):
                v = Float32(0.0)
            mGm[i * G + g] = v
            if g >= Int32(1):
                if v > Float32(0.0):
                    dl = Int32(1)
        mDl[i] = dl


@cute.kernel
def _atoms_kernel(
    mSid: cute.Tensor,
    mDs: cute.Tensor,
    mPos: cute.Tensor,
    mHeadTab: cute.Tensor,
    mGrpTab: cute.Tensor,
    mAm8: cute.Tensor,
    mAm32: cute.Tensor,
    mSid32: cute.Tensor,
    mSid64: cute.Tensor,
    mPosOut: cute.Tensor,
    mHm: cute.Tensor,
    mHmM: cute.Tensor,
    mGm: cute.Tensor,
    mDl: cute.Tensor,
    mFlag: cute.Tensor,
    mCharge: cute.Tensor,
    mSpin: cute.Tensor,
    mDsid: cute.Tensor,
    mAtomf: cute.Tensor,
    mZ: cute.Tensor,
    mZm: cute.Tensor,
    mDs32: cute.Tensor,
    S: Int32,
    A: Int32,
    H: Int32,
    G: Int32,
    DF: Int32,
    NF: Int32,
    mSrc: cute.Tensor,
    mP2f: cute.Tensor,
    USE_SRC: cutlass.Constexpr,
):
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    _atoms_body(
        mSid,
        mDs,
        mPos,
        mHeadTab,
        mGrpTab,
        mAm8,
        mAm32,
        mSid32,
        mSid64,
        mPosOut,
        mHm,
        mHmM,
        mGm,
        mDl,
        mFlag,
        mCharge,
        mSpin,
        mDsid,
        mAtomf,
        mZ,
        mZm,
        mDs32,
        S,
        A,
        H,
        G,
        DF,
        NF,
        bid * NT + tid,
        mSrc,
        mP2f,
        USE_SRC,
    )


@cute.kernel
def _over_kernel(
    mCnt: cute.Tensor,
    mSid: cute.Tensor,
    mWords: cute.Tensor,
    S: Int32,
    A: Int32,
    cap: Int32,
    mAcc: cute.Tensor,
):
    """Bit ``s & 31`` of word ``s >> 5`` |= 1 for every row of sample ``s`` whose true image count exceeds ``cap``."""
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * NT + tid
    if i < A:
        s = Int64(mSid[i])
        if s >= Int64(0):
            if s < Int64(S):
                if mCnt[i] > cap:
                    s32 = Int32(s)
                    k = s32 & Int32(31)
                    bit = Int32(-2147483648)
                    if k < Int32(31):
                        bit = Int32(1) << k
                    cute.arch.atomic_or(mWords.iterator + (s32 >> Int32(5)), bit)
                    cute.arch.atomic_or(mAcc.iterator + (s32 >> Int32(5)), bit)


def _make_host_atoms(use_src: bool):
    """The ``atoms`` host function with the caller-positions gather compiled in (``use_src``) or out."""

    @cute.jit
    def _host_atoms(
        mSid, mDs, mPos, mHeadTab, mGrpTab, mAm8, mAm32, mSid32, mSid64, mPosOut, mHm, mHmM, mGm, mDl, mFlag,
        mCharge, mSpin, mDsid, mAtomf, mZ, mZm, mDs32, S: Int32, A: Int32, H: Int32, G: Int32, DF: Int32, NF: Int32, GR: Int32, stream,
        mSrc, mP2f,
    ):  # fmt: skip
        _atoms_kernel(
            mSid,
            mDs,
            mPos,
            mHeadTab,
            mGrpTab,
            mAm8,
            mAm32,
            mSid32,
            mSid64,
            mPosOut,
            mHm,
            mHmM,
            mGm,
            mDl,
            mFlag,
            mCharge,
            mSpin,
            mDsid,
            mAtomf,
            mZ,
            mZm,
            mDs32,
            S,
            A,
            H,
            G,
            DF,
            NF,
            mSrc,
            mP2f,
            use_src,
        ).launch(grid=[GR, 1, 1], block=[NT, 1, 1], stream=stream)

    return _host_atoms


@cute.jit
def _host_over(mCnt, mSid, mWords, S: Int32, A: Int32, cap: Int32, GR: Int32, stream, mAcc):  # fmt: skip
    _over_kernel(mCnt, mSid, mWords, S, A, cap, mAcc).launch(
        grid=[GR, 1, 1], block=[NT, 1, 1], stream=stream
    )


@cute.jit
def _ovf_bit(mOvf: cute.Tensor, s: Int32, W: Int32) -> Int32:
    """1 iff sample ``s`` (0 <= s) has its bit set in the ``W`` overflow words (an id beyond the words is never flagged)."""
    bad = Int32(0)
    if s >= Int32(0):
        if (s >> Int32(5)) < W:
            bad = (Int32(mOvf[s >> Int32(5)]) >> (s & Int32(31))) & Int32(1)
    return bad


@cute.kernel
def _finish_kernel(mF: cute.Tensor, mF2p: cute.Tensor, mFtk: cute.Tensor, mE: cute.Tensor, mSlot: cute.Tensor, mEtk: cute.Tensor,
                   mOvf: cute.Tensor, mSid: cute.Tensor, mSa: cute.Tensor, T: Int32, NB: Int32, KS: Int32, W: Int32, KF: Int32,
                   PS: Int32):  # fmt: skip
    """The step's outputs in the caller's layout: ``ftk[i] = f[f2p[i]]`` (the gradient forces of caller row i, already ``-dE/dpos``; a caller row is never a padding row, so the torch chain's ``* atom_mask`` is a multiply by 1.0 -- skipped, bitwise) and ``etk[s] = e[s, slot[s]]`` (each sample's owning-slot fp64 energy)."""
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * NT + tid
    if i < T:
        g = Int32(mF2p[i])
        base = g * 3
        if PS != Int32(0):
            base = (g * KF + Int32(mSa[g])) * 3
        bad = Int32(0)
        if W > Int32(0):
            bad = _ovf_bit(mOvf, Int32(mSid[g]), W)
        for e in cutlass.range_constexpr(3):
            v = mF[base + e]
            if bad != Int32(0):
                v = Float32(float("nan"))
            mFtk[i * 3 + e] = v
    if i < NB:
        ev = mE[i * KS + Int32(mSlot[i])]
        if W > Int32(0):
            if _ovf_bit(mOvf, i, W) != Int32(0):
                ev = Float64(float("nan"))
        mEtk[i] = ev


@cute.jit
def _host_finish(mF, mF2p, mFtk, mE, mSlot, mEtk, mOvf, mSid, mSa, T: Int32, NB: Int32, KS: Int32, W: Int32, KF: Int32, PS: Int32,
                 GR: Int32, stream):  # fmt: skip
    _finish_kernel(mF, mF2p, mFtk, mE, mSlot, mEtk, mOvf, mSid, mSa, T, NB, KS, W, KF, PS).launch(
        grid=[GR, 1, 1], block=[NT, 1, 1], stream=stream
    )


@cute.kernel
def _owned_kernel(mF: cute.Tensor, mSa: cute.Tensor, mMask: cute.Tensor, mE: cute.Tensor, mSlot: cute.Tensor, mSt: cute.Tensor,
                  mFo: cute.Tensor, mEo: cute.Tensor, mSto: cute.Tensor, mOvf: cute.Tensor, mSid: cute.Tensor,
                  PN: Int32, S: Int32, KS: Int32, KF: Int32, PS: Int32, STK: Int32, W: Int32, ST3: Int32):  # fmt: skip
    """``runtime._owned`` in one launch (the packed layout, every caller): ``fo[g] = f[g, sa[g]] * mask[g]``, ``eo[s] = e[s, slot[s]]`` (fp64), and the stress: ``STK`` = 2 gathers the direct ``(K, S, 6)`` by the owning slot, 1 copies the gradient ``(S, 6)``, 0 has none."""
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * NT + tid
    if i < PN:
        base = i * 3
        if PS != Int32(0):
            base = (i * KF + Int32(mSa[i])) * 3
        bad = Int32(0)
        if W > Int32(0):
            bad = _ovf_bit(mOvf, Int32(mSid[i]), W)
        m = mMask[i]
        for e in cutlass.range_constexpr(3):
            v = mF[base + e] * m
            if bad != Int32(0):
                v = Float32(float("nan"))
            mFo[i * 3 + e] = v
    if i < S:
        bad = Int32(0)
        if W > Int32(0):
            bad = _ovf_bit(mOvf, i, W)
        ev = mE[i * KS + Int32(mSlot[i])]
        if bad != Int32(0):
            ev = Float64(float("nan"))
        mEo[i] = ev
        if STK != Int32(0):
            sb = i * 6
            if STK == Int32(2):
                sb = (Int32(mSlot[i]) * S + i) * 6
            if ST3 != Int32(0):
                for e in cutlass.range_constexpr(9):
                    sv = mSt[sb + _VOIGT_OF_3X3[e]]
                    if bad != Int32(0):
                        sv = Float32(float("nan"))
                    mSto[i * 9 + e] = sv
            else:
                for e in cutlass.range_constexpr(6):
                    sv = mSt[sb + e]
                    if bad != Int32(0):
                        sv = Float32(float("nan"))
                    mSto[i * 6 + e] = sv


@cute.jit
def _host_owned(mF, mSa, mMask, mE, mSlot, mSt, mFo, mEo, mSto, mOvf, mSid, PN: Int32, S: Int32, KS: Int32, KF: Int32, PS: Int32,
                STK: Int32, W: Int32, ST3: Int32, GR: Int32, stream):  # fmt: skip
    _owned_kernel(
        mF, mSa, mMask, mE, mSlot, mSt, mFo, mEo, mSto, mOvf, mSid, PN, S, KS, KF, PS, STK, W, ST3
    ).launch(grid=[GR, 1, 1], block=[NT, 1, 1], stream=stream)


_VOIGT_OF_3X3 = (0, 5, 4, 5, 1, 3, 4, 3, 2)


@cute.kernel
def _stress3_kernel(mSt: cute.Tensor, mSto: cute.Tensor, S: Int32):
    """``(S, 6)`` Voigt -> the symmetric ``(S, 3, 3)`` (``voigt_to_matrix``, bitwise: a copy of each entry)."""
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * NT + tid
    if i < S:
        for e in cutlass.range_constexpr(9):
            mSto[i * 9 + e] = mSt[i * 6 + _VOIGT_OF_3X3[e]]


@cute.jit
def _host_stress3(mSt, mSto, S: Int32, GR: Int32, stream):  # fmt: skip
    _stress3_kernel(mSt, mSto, S).launch(grid=[GR, 1, 1], block=[NT, 1, 1], stream=stream)


_CACHE: dict = {}
_DT = {torch.int32: Int32, torch.int64: Int64}


def _flat(dtype, align):
    return make_fake_tensor(dtype, (cute.sym_int(),), stride=(1,), assumed_align=align)


def _atoms_fn(sid_dtype, ds_dtype, z_dtype=torch.int64, use_src: bool = False):
    key = ("atoms", sid_dtype, ds_dtype, z_dtype, use_src)
    fn = _CACHE.get(key)
    if fn is None:
        sd, dd, zd = _DT[sid_dtype], _DT[ds_dtype], _DT[z_dtype]
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _make_host_atoms(use_src),
            _flat(sd, 4), _flat(dd, 4), _flat(Float32, 4), _flat(Float32, 4), _flat(Float32, 4),
            _flat(Uint8, 1), _flat(Int32, 4), _flat(Int32, 4), _flat(Int64, 8), _flat(Float32, 4),
            _flat(Float32, 4), _flat(Float32, 4), _flat(Float32, 4), _flat(Int32, 4), _flat(Int32, 4),
            _flat(Float32, 4), _flat(Float32, 4), _flat(Int64, 8), _flat(Float32, 4), _flat(zd, 4), _flat(Int64, 8), _flat(Int32, 4),
            Int32(1), Int32(1), Int32(1), Int32(1), Int32(1), Int32(1), Int32(1), stream, _flat(Float32, 4), _flat(Int32, 4),
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE[key] = fn
    return fn


def _over_fn(sid_dtype):
    key = ("over", sid_dtype)
    fn = _CACHE.get(key)
    if fn is None:
        sd = _DT[sid_dtype]
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _host_over, _flat(Int32, 4), _flat(sd, 4), _flat(Int32, 4),
            Int32(1), Int32(1), Int32(1), Int32(1), stream, _flat(Int32, 4),
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE[key] = fn
    return fn


def available() -> bool:
    return torch.cuda.is_available()


_SCRATCH: dict = {}


def _scratch(device, a: int, s: int):
    """Throw-away targets / sources for the groups a caller does not want (cached per device and size: no allocation in a capture after the eager warm-up): ``(zeros (S,) fp32, dsid (A,) int64, atomf (2A,) fp32, z (A,) int64, zmask (A,) int64, ds32 (S,) int32)``."""
    key = (device, a, s)
    hit = _SCRATCH.get(key)
    if hit is None:
        hit = _SCRATCH[key] = (
            torch.zeros(max(s, 1), dtype=torch.float32, device=device),
            torch.empty(max(a, 1), dtype=torch.int64, device=device),
            torch.empty(2 * max(a, 1), dtype=torch.float32, device=device),
            torch.zeros(max(a, 1), dtype=torch.int64, device=device),
            torch.empty(max(a, 1), dtype=torch.int64, device=device),
            torch.empty(max(s, 1), dtype=torch.int32, device=device),
        )
    return hit


_SRC_SCRATCH: dict = {}


def _src_args(src_pos, src_map, device, a: int):
    """The caller-positions gather of ``atoms``: ``src_pos`` (T, 3) fp32 contiguous and ``src_map`` (A,) int32 (packed row -> caller row, -1 = padding), both or neither; scratch stand-ins when unused."""
    if (src_pos is None) != (src_map is None):
        raise ValueError("geom_glue: src_pos and src_map go together")
    if src_pos is None:
        z = _SRC_SCRATCH.get(device)
        if z is None:
            z = _SRC_SCRATCH[device] = (
                torch.zeros(3, dtype=torch.float32, device=device),
                torch.zeros(1, dtype=torch.int32, device=device),
            )
        return z[0], z[1], False
    if (
        src_pos.dtype != torch.float32
        or not src_pos.is_contiguous()
        or src_map.dtype != torch.int32
        or int(src_map.numel()) != a
    ):
        raise ValueError(
            "geom_glue: src_pos must be contiguous fp32 (T, 3), src_map int32 with one entry per packed row"
        )
    return src_pos.reshape(-1), src_map.reshape(-1), True


def atoms(
    sid,
    dataset_id,
    pos,
    head_tab,
    group_tab,
    amask,
    am32,
    sid32,
    sid64,
    pos_out,
    hm,
    hm_masked,
    gm,
    dl32,
    flag,
    dense_from,
    charge=None,
    spin=None,
    dsid=None,
    atomf=None,
    z=None,
    zmask=None,
    ds32=None,
    src_pos=None,
    src_map=None,
) -> None:
    """Run the per-atom glue (module docstring)."""
    a, s = int(sid.numel()), int(dataset_id.numel())
    h, g = int(head_tab.shape[1]), int(group_tab.shape[1])
    if max(a * max(h, g, 3), s) >= 2**31:
        raise ValueError("geom_glue.atoms: index range above 2**31")
    nf = int(flag.numel())
    zs, d_scr, f_scr, z_scr, zm_scr, ds_scr = _scratch(sid.device, a, s)
    if charge is None or spin is None or dsid is None or atomf is None:
        charge, spin, dsid, atomf = zs, zs, d_scr, f_scr
    if z is None or zmask is None or ds32 is None:
        z, zmask, ds32 = z_scr, zm_scr, ds_scr
    src, smap, use_src = _src_args(src_pos, src_map, sid.device, a)
    fn = _atoms_fn(sid.dtype, dataset_id.dtype, z.dtype, use_src)
    fn(
        sid.reshape(-1), dataset_id.reshape(-1), pos.reshape(-1), head_tab.reshape(-1), group_tab.reshape(-1),
        amask.view(torch.uint8).reshape(-1), am32.reshape(-1), sid32.reshape(-1), sid64.reshape(-1), pos_out.reshape(-1),
        hm.reshape(-1), hm_masked.reshape(-1), gm.reshape(-1), dl32.reshape(-1), flag, charge.reshape(-1), spin.reshape(-1),
        dsid.reshape(-1), atomf.reshape(-1), z.reshape(-1), zmask.reshape(-1), ds32.reshape(-1), s, a, h, g, int(dense_from), nf,
        max(1, (max(a, s, nf) + NT - 1) // NT), src, smap,
    )  # fmt: skip


def overflow(cnt, sid, words, cap: int, samples: int, acc=None) -> None:
    """``words`` (W,) int32 |= the per-sample overflow bitmask, one launch (``words`` was zeroed by :func:`atoms`, passed as its ``flag``)."""
    a = int(sid.numel())
    if acc is None:
        acc = words
    elif acc.dtype != torch.int32 or int(acc.numel()) < int(words.numel()):
        raise ValueError(
            "geom_glue.overflow: acc must be int32 with at least as many words as the overflow words"
        )
    fn = _over_fn(sid.dtype)
    fn(
        cnt.reshape(-1),
        sid.reshape(-1),
        words,
        int(samples),
        a,
        int(cap),
        max(1, (a + NT - 1) // NT),
        acc.reshape(-1),
    )


def _finish_fn(f2p_dtype, slot_dtype, sid_dtype, sa_dtype):
    key = ("finish", f2p_dtype, slot_dtype, sid_dtype, sa_dtype)
    fn = _CACHE.get(key)
    if fn is None:
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _host_finish, _flat(Float32, 4), _flat(_DT[f2p_dtype], 4), _flat(Float32, 4), _flat(Float64, 8), _flat(_DT[slot_dtype], 4),
            _flat(Float64, 8), _flat(Int32, 4), _flat(_DT[sid_dtype], 4), _flat(_DT[sa_dtype], 4), Int32(1), Int32(1), Int32(1), Int32(1),
            Int32(1), Int32(1), Int32(1), stream, options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE[key] = fn
    return fn


def finish(
    forces, f2p, forces_out, energy, slot, energy_out, overflow=None, sid=None, slot_a=None
) -> None:
    """The step's caller-layout outputs, one launch: ``forces_out`` (T, 3) fp32 = ``forces.reshape(-1, 3)[f2p]`` (the packed gradient forces, ``(P, N, 3)`` fp32) and ``energy_out`` (B,) fp64 = ``energy[s, slot[s]]`` for s < B (``energy`` (S, K) fp64, ``slot`` (S,) int32 / int64)."""
    t, nb = int(f2p.numel()), int(energy_out.numel())
    if (
        forces.dtype != torch.float32
        or energy.dtype != torch.float64
        or energy_out.dtype != torch.float64
        or forces_out.dtype != torch.float32
    ):
        raise ValueError("geom_glue.finish: forces / forces_out fp32, energy / energy_out fp64")
    if nb > int(energy.shape[0]) or int(slot.numel()) < nb or int(forces_out.numel()) != 3 * t:
        raise ValueError("geom_glue.finish: shape mismatch")
    if (overflow is None) != (sid is None):
        raise ValueError("geom_glue.finish: overflow and sid go together")
    if overflow is None:
        w, ovf, sid_ = 0, _dummy_words(forces.device), f2p
    else:
        if overflow.dtype != torch.int32 or sid.dtype not in (torch.int32, torch.int64):
            raise ValueError("geom_glue.finish: overflow int32, sid int32 / int64")
        w, ovf, sid_ = int(overflow.numel()), overflow.reshape(-1), sid.reshape(-1)
    if slot_a is None:
        kf, ps, sa = 1, 0, f2p.reshape(-1)
    else:
        if (
            forces.dim() != 4
            or int(forces.shape[-1]) != 3
            or slot_a.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "geom_glue.finish: per-slot forces (P, N, K, 3) fp32 with slot_a (P N,) int32 / int64"
            )
        if (
            int(slot_a.numel()) != int(forces.shape[0]) * int(forces.shape[1])
            or not forces.is_contiguous()
        ):
            raise ValueError(
                "geom_glue.finish: slot_a must have one entry per packed row; forces contiguous"
            )
        kf, ps, sa = int(forces.shape[2]), 1, slot_a.reshape(-1)
    fn = _finish_fn(f2p.dtype, slot.dtype, sid_.dtype, sa.dtype)
    fn(forces.reshape(-1), f2p.reshape(-1), forces_out.reshape(-1), energy.reshape(-1), slot.reshape(-1), energy_out.reshape(-1), ovf, sid_, sa, t,
       nb, int(energy.shape[1]), w, kf, ps, max(1, (max(t, nb) + NT - 1) // NT))  # fmt: skip


_DUMMY: dict = {}


def _dummy_words(device):
    """A 1-word int32 tensor per device: the never-read ``overflow`` argument of an unguarded ``finish`` (``W = 0``)."""
    d = _DUMMY.get(device)
    if d is None:
        d = _DUMMY[device] = torch.zeros(1, dtype=torch.int32, device=device)
    return d


def _owned_fn(sa_dtype, slot_dtype, sid_dtype):
    key = ("owned", sa_dtype, slot_dtype, sid_dtype)
    fn = _CACHE.get(key)
    if fn is None:
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _host_owned, _flat(Float32, 4), _flat(_DT[sa_dtype], 4), _flat(Float32, 4), _flat(Float64, 8), _flat(_DT[slot_dtype], 4),
            _flat(Float32, 4), _flat(Float32, 4), _flat(Float64, 8), _flat(Float32, 4), _flat(Int32, 4), _flat(_DT[sid_dtype], 4),
            Int32(1), Int32(1), Int32(1), Int32(1), Int32(1), Int32(1), Int32(1), Int32(1), Int32(1), stream, options="--enable-tvm-ffi",
        )  # fmt: skip
        _CACHE[key] = fn
    return fn


def stress_3x3(stress: torch.Tensor) -> torch.Tensor:
    """``(S, 6)`` fp32 Voigt (``xx yy zz yz xz xy``) -> a new symmetric ``(S, 3, 3)`` fp32, one launch (bitwise ``voigt_to_matrix``)."""
    if (
        stress.dtype != torch.float32
        or not stress.is_contiguous()
        or stress.dim() != 2
        or int(stress.shape[1]) != 6
    ):
        raise ValueError("geom_glue.stress_3x3: (S, 6) fp32 contiguous")
    s = int(stress.shape[0])
    out = torch.empty((s, 3, 3), dtype=torch.float32, device=stress.device)
    if s == 0:
        return out
    fn = _CACHE.get("stress3")
    if fn is None:
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = _CACHE["stress3"] = cute.compile(
            _host_stress3,
            _flat(Float32, 4),
            _flat(Float32, 4),
            Int32(1),
            Int32(1),
            stream,
            options="--enable-tvm-ffi",
        )
    fn(stress.reshape(-1), out.reshape(-1), s, max(1, (s + NT - 1) // NT))
    return out


def owned(
    forces,
    slot_a,
    mask,
    energy,
    slot_s,
    stress,
    overflow,
    sid,
    per_slot: bool,
    stress_3x3: bool = False,
):
    """``OptimizedRuntime._owned`` in ONE launch (packed layout): returns ``(e (S,) fp64, f (P, N, 3) fp32, st (S, 6) fp32 | None)`` (``stress_3x3``: ``st`` is the symmetric ``(S, 3, 3)`` the toolkit wrapper returns, written by the same launch)."""
    if (
        forces.dtype != torch.float32
        or energy.dtype != torch.float64
        or mask.dtype != torch.float32
    ):
        raise ValueError("geom_glue.owned: forces / mask fp32, energy fp64")
    if (overflow is None) != (sid is None):
        raise ValueError("geom_glue.owned: overflow and sid go together")
    dev = forces.device
    p, n = int(mask.shape[0]), int(mask.shape[1])
    pn, s, ks = p * n, int(energy.shape[0]), int(energy.shape[1])
    if per_slot:
        if (
            forces.dim() != 4
            or forces.shape[-1] != 3
            or int(forces.shape[0]) * int(forces.shape[1]) != pn
        ):
            raise ValueError("geom_glue.owned: per-slot forces must be (P, N, K, 3)")
        kf = int(forces.shape[2])
        sa = slot_a.reshape(-1)
    else:
        if int(forces.numel()) != pn * 3:
            raise ValueError("geom_glue.owned: owner-slot forces must be (P, N, 3)")
        kf, sa = 1, slot_s
    if not (forces.is_contiguous() and energy.is_contiguous() and mask.is_contiguous()):
        raise ValueError("geom_glue.owned: forces / energy / mask must be contiguous")
    stk = 0
    if stress is not None:
        if stress.dtype != torch.float32 or not stress.is_contiguous():
            raise ValueError("geom_glue.owned: stress fp32 contiguous")
        stk = 2 if stress.dim() == 3 else 1
    f_out = torch.empty((p, n, 3), dtype=torch.float32, device=dev)
    e_out = torch.empty((s,), dtype=torch.float64, device=dev)
    st_out = (
        None
        if stress is None
        else torch.empty((s, 3, 3) if stress_3x3 else (s, 6), dtype=torch.float32, device=dev)
    )
    if overflow is None:
        w, ovf, sid_ = 0, _dummy_words(dev), slot_s
    else:
        if overflow.dtype != torch.int32 or sid.dtype not in (torch.int32, torch.int64):
            raise ValueError("geom_glue.owned: overflow int32, sid int32 / int64")
        w, ovf, sid_ = int(overflow.numel()), overflow.reshape(-1), sid.reshape(-1)
    fn = _owned_fn(sa.dtype, slot_s.dtype, sid_.dtype)
    fn(forces.reshape(-1), sa, mask.reshape(-1), energy.reshape(-1), slot_s.reshape(-1), forces.reshape(-1) if st_out is None else stress.reshape(-1),
       f_out.reshape(-1), e_out, f_out.reshape(-1) if st_out is None else st_out.reshape(-1), ovf, sid_, pn, s, ks, kf, int(per_slot), stk, w,
       int(bool(stress_3x3) and st_out is not None), max(1, (max(pn, s) + NT - 1) // NT))  # fmt: skip
    return e_out, f_out, st_out
