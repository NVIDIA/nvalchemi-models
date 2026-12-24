# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import torch  # noqa: F401
from cutlass import Float32, Int32, Int64  # noqa: F401

DH = 128
CT = 32
LOG2E = 1.4426950408889634
CAP_KNEE = 8.0
CAP_W = 2.0

from cutlass.base_dsl.array import LoadCacheModifier  # noqa: E402
from cutlass.experimental import primitives as _prims  # noqa: E402


def _cpa(dst, src, size, modifier="cg"):
    return _prims.cp_async_shared_global(dst, src, size, LoadCacheModifier(modifier))


@cute.jit
def _logit_cap(x):
    ax = cute.arch.fmax(x, -x)
    e = cute.math.exp2((ax - Float32(CAP_KNEE)) * Float32(-2.0 * LOG2E / CAP_W), fastmath=True)
    y = Float32(CAP_KNEE) + Float32(CAP_W) * (
        (Float32(1.0) - e) * cute.math.rcp(Float32(1.0) + e, approx=True)
    )
    ys = y if x >= Float32(0.0) else -y
    return x if ax <= Float32(CAP_KNEE) else ys


@cute.jit
def _split3(src: cute.Tensor, n: cutlass.Constexpr[int]):
    """Split an even-length fp32 register vector into three bf16 pieces (hi, mid, lo: each the rounding of the residual)."""
    hb = cute.make_rmem_tensor(cute.make_layout(n), cutlass.BFloat16)
    hb.store(src.load().to(cutlass.BFloat16))
    hw = cute.recast_tensor(hb, Int32)
    r1 = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for e in cutlass.range_constexpr(n // 2):
        r1[2 * e] = src[2 * e] - (hw[e] << 16).bitcast(Float32)
        r1[2 * e + 1] = src[2 * e + 1] - (hw[e] & Int32(-65536)).bitcast(Float32)
    mb = cute.make_rmem_tensor(cute.make_layout(n), cutlass.BFloat16)
    mb.store(r1.load().to(cutlass.BFloat16))
    mw = cute.recast_tensor(mb, Int32)
    r2 = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    for e in cutlass.range_constexpr(n // 2):
        r2[2 * e] = r1[2 * e] - (mw[e] << 16).bitcast(Float32)
        r2[2 * e + 1] = r1[2 * e + 1] - (mw[e] & Int32(-65536)).bitcast(Float32)
    lb = cute.make_rmem_tensor(cute.make_layout(n), cutlass.BFloat16)
    lb.store(r2.load().to(cutlass.BFloat16))
    return hb, mb, lb


@cute.jit
def _fold_load(mPair, mT, mB, ent_base: Int64, base, e0, e1, lane, fpr, ftt, fbb):
    """Loads of one 128-entry batch: lane holds entries base + 4 lane + j (j < 4); entries >= e1 read entry e0."""
    for j in cutlass.range_constexpr(4):
        e = base + 4 * lane + j
        ei = ent_base + Int64(e if e < e1 else e0)
        fpr[j] = mPair[ei]
        ftt[j] = mT[ei]
        fbb[j] = mB[ei]


@cute.jit
def _fold_load_v(mPair, mT, mB, g0: Int64, lane, fpr, ftt, fbb):
    """Vector loads of one 128-entry batch starting at the 16-byte aligned pool index g0 (lane: entries 4 lane + j)."""
    g = g0 + Int64(4 * lane)
    fpr.store(
        cute.make_tensor(mPair.iterator + cute.assume(g, divby=4), cute.make_layout(4)).load()
    )
    ftt.store(cute.make_tensor(mT.iterator + cute.assume(g, divby=4), cute.make_layout(4)).load())
    fbb.store(cute.make_tensor(mB.iterator + cute.assume(g, divby=4), cute.make_layout(4)).load())


@cute.jit
def _fold_terms(
    fpr,
    ftt,
    fbb,
    base,
    e0,
    e1,
    lane,
    pr0,
    wrow,
    pitch: cutlass.Constexpr[int],
    sC2,
    c2b,
    fky,
    fsl,
    fcs,
):
    """Keys, band-buffer slots and in-lane run prefix sums of the batch's terms 2^(t c2 + b2) (entries outside [e0, e1): term 0, unique negative key)."""
    for j in cutlass.range_constexpr(4):
        ej = base + 4 * lane + j
        valid = (ej >= e0) & (ej < e1)
        lr = fpr[j] - pr0
        lr = lr if valid else Int32(0)
        sl = (wrow + lr // CT) * pitch + lr % CT
        fsl[j] = sl
        tv = cute.math.exp2(ftt[j] * sC2[c2b + sl] + fbb[j], fastmath=True)
        tv = tv if valid else Float32(0.0)
        fky[j] = fpr[j] if valid else Int32(-1) - (4 * lane + j)
        if cutlass.const_expr(j == 0):
            fcs[0] = tv
        else:
            fcs[j] = tv + fcs[j - 1] if fky[j] == fky[j - 1] else tv


@cute.jit
def _fold_scan_store(fky, fsl, fcs, lane, sBd, bdb):
    """Cross-lane segmented inclusive scan of the lanes' last runs (lanes are contiguous in entry order), carry of the previous lane into this lane's first run, then each run end adds its sum into the band buffer (once per pair)."""
    val = fcs[3]
    key = fky[3]
    ku = cute.arch.shuffle_sync_up(key, 1)
    same = (lane >= 1) & (ku == key)
    dm = Int32(cute.arch.vote_ballot_sync(same))
    y2 = dm & (dm << 1)
    y4 = y2 & (y2 << 2)
    y8 = y4 & (y4 << 4)
    y16 = y8 & (y8 << 8)
    lv = Int32(0)
    lv = Int32(1) if dm != 0 else lv
    lv = Int32(2) if y2 != 0 else lv
    lv = Int32(3) if y4 != 0 else lv
    lv = Int32(4) if y8 != 0 else lv
    lv = Int32(5) if y16 != 0 else lv
    for d in cutlass.range(lv):
        off = Int32(1) << d
        tu = cute.arch.shuffle_sync_up(val, off)
        kq = cute.arch.shuffle_sync_up(key, off)
        if (lane >= off) & (kq == key):
            val = val + tu
    cin = cute.arch.shuffle_sync_up(val, 1)
    kin = cute.arch.shuffle_sync_up(key, 1)
    carry = cin if (lane >= 1) & (kin == fky[0]) else Float32(0.0)
    knext = cute.arch.shuffle_sync_down(fky[0], 1)
    for j in cutlass.range_constexpr(4):
        tot = fcs[j] + carry if fky[j] == fky[0] else fcs[j]
        if cutlass.const_expr(j < 3):
            endj = fky[j + 1] != fky[j]
        else:
            endj = (lane == 31) | (knext != fky[3])
        if (fky[j] >= 0) & endj:
            sBd[bdb + fsl[j]] = sBd[bdb + fsl[j]] + tot
    cute.arch.sync_warp()


def _flat(t):
    """1-D view over the storage span of a strided tensor (same memory, element offsets = the tensor's own strides)."""
    span = 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))
    return t.as_strided((span,), (1,), t.storage_offset())


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=align
    )


def _out_ht(o, lse, p_, n):
    """HT of the destination-strided outputs (o = [.., hl:] of [P, N, HT, DH], lse = [.., hl:] of [P, HT, N]); the kernels address o at ((lp N + r) HT + h) DH + d and lse at (lp HT + h) N + r from the views' own first elements."""
    nl = int(o.shape[0])
    ht = int(o.stride(2)) // DH
    ok = o.stride(2) == ht * DH and o.stride(3) == DH and o.stride(4) == 1
    ok = (
        ok
        and (p_ == 1 or o.stride(1) == n * ht * DH)
        and (nl == 1 or o.stride(0) == p_ * n * ht * DH)
    )
    ok = ok and lse.stride(3) == 1 and lse.stride(2) == n
    ok = ok and (p_ == 1 or lse.stride(1) == ht * n) and (nl == 1 or lse.stride(0) == p_ * ht * n)
    if not ok:
        raise ValueError(
            f"unexpected output strides o {tuple(o.stride())} lse {tuple(lse.stride())}"
        )
    return ht
