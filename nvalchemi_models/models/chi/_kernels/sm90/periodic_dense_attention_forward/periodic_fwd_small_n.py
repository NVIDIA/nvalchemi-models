# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""EXACT periodic dense-head attention FORWARD on contract-v3 TILE-SPARSE tables, Hopper (sm_90a), CuTe DSL, six_term."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import LayoutEnum

F32 = Float32
I32 = Int32
BF16 = BFloat16

DH = 128
BM = 128
BN = 32
NWG = 2
NT = 128 * NWG
NTH = NT + 128
CONSUMER_REGS = 208
PRODUCER_REGS = 88
if not (128 * PRODUCER_REGS + NT * CONSUMER_REGS <= 168 * NTH):
    raise AssertionError("setmaxnreg must fit the launch register pool")
ITEMS = 2 * (BN // 16)
CAP_KNEE = 8.0
CAP_W = 2.0
LOG2E = 1.4426950408889634
HALF_PAIR = (BM // 2) * BN
SW = (BM // NWG) * BN
PAIRS = ((0, 2), (2, 0), (1, 1), (0, 1), (1, 0), (0, 0))


@cute.jit
def _fmax(a, b):
    return a if a > b else b


@cute.jit
def _fexp(x):
    return cute.math.exp2(x * LOG2E, fastmath=True)


@cute.jit
def _tanh_pos(y):
    return 1.0 - 2.0 * cute.arch.rcp_approx(_fexp(2.0 * y) + 1.0)


@cute.jit
def _cap(x):
    a = x if x >= 0.0 else -x
    mag = CAP_KNEE + CAP_W * _tanh_pos((a - CAP_KNEE) * (1.0 / CAP_W))
    sat = mag if x > 0.0 else -mag
    return x if a <= CAP_KNEE else sat


@cute.jit
def _split3_ssa(x):
    """fp32 TensorSSA -> three bf16 TensorSSA pieces (hi, mid, lo): hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid); bf16 -> fp32 is exact."""
    hi = x.to(BF16)
    r1 = x - hi.to(F32)
    mid = r1.to(BF16)
    r2 = r1 - mid.to(F32)
    lo = r2.to(BF16)
    return hi, mid, lo


@cute.jit
def _gld8(addr):
    """Eight fp32 at byte address addr (16-byte aligned) as a TensorSSA (two 128-bit global loads)."""
    return cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((8,), stride=(1,)),
    ).load()


@cute.jit
def _split3_flat(xr, o0, o1, o2, n: cutlass.Constexpr):
    """xr: rmem (n,) fp32, consumed (left holding the last residual) -> o0 / o1 / o2: rmem (n,) bf16 pieces hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid)."""
    outs = (o0, o1, o2)
    for pc in cutlass.range_constexpr(3):
        for i in cutlass.range_constexpr(n // 2):
            v = cute.make_tensor(xr.iterator + 2 * i, cute.make_layout(2)).load()
            cute.make_tensor(outs[pc].iterator + 2 * i, cute.make_layout(2)).store(v.to(BF16))
        if const_expr(pc < 2):
            pu = cute.recast_tensor(outs[pc], cutlass.Uint32)
            rb = cute.make_rmem_tensor((n,), F32)
            ru = cute.recast_tensor(rb, cutlass.Uint32)
            for i in cutlass.range_constexpr(n // 2):
                u = pu[i]
                ru[2 * i] = u << 16
                ru[2 * i + 1] = u & cutlass.Uint32(0xFFFF0000)
            for i in cutlass.range_constexpr(n):
                xr[i] = xr[i] - rb[i]


@cute.jit
def _ldg8(addr, frag):
    """Two 128-bit global loads: 8 fp32 at byte address addr (16-byte aligned) into the rmem view frag."""
    src = cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((8,), stride=(1,)),
    )
    cute.autovec_copy(src, frag)


@cute.jit
def _ldg2(addr, frag):
    """One 64-bit global load: 2 fp32 at byte address addr (8-byte aligned) into the rmem view frag."""
    src = cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=8),
        cute.make_layout((2,), stride=(1,)),
    )
    cute.autovec_copy(src, frag)


@cute.jit
def _ldg4i(addr, frag):
    """One 128-bit global load: 4 int32 at byte address addr (16-byte aligned) into the rmem view frag."""
    src = cute.make_tensor(
        cute.make_ptr(I32, addr, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((4,), stride=(1,)),
    )
    cute.autovec_copy(src, frag)


@cute.jit
def _ldg4f(addr, frag):
    """One 128-bit global load: 4 fp32 at byte address addr (16-byte aligned) into the rmem view frag."""
    src = cute.make_tensor(
        cute.make_ptr(F32, addr, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((4,), stride=(1,)),
    )
    cute.autovec_copy(src, frag)


@cute.jit
def _ent_ok(a4, elo, ehi, TOT):
    """The 16-byte entry quad at absolute pool index a4 overlaps the tile range [elo, ehi) and lies in the pool."""
    return (a4 >= 0) and (a4 + 4 <= TOT) and (a4 + 3 >= elo) and (a4 < ehi)


@cute.jit
def _ent_valid(a4, k: cutlass.Constexpr, elo, ehi, TOT, pk, plo, phi):
    """Entry a4 + k is inside the tile range, loaded, and belongs to this warpgroup's rows."""
    return (a4 + 4 <= TOT) and (a4 + k >= elo) and (a4 + k < ehi) and (pk >= plo) and (pk < phi)


@cute.jit
def _ent_load(pbase, tbase, bbase, a4, elo, ehi, TOT, rp, rt, rb, rn):
    """Entry group load of this lane: the four entries at absolute pool index a4 .. a4 + 3 (16-byte aligned) into rp / rt / rb (rmem (4,)), skipped when the quad is outside the tile range or the pool; rn = the pair ids of the entries just before / after the quad (-1 outside the tile range)."""
    if _ent_ok(a4, elo, ehi, TOT):
        _ldg4i(pbase + 4 * a4, rp)
        _ldg4f(tbase + 4 * a4, rt)
        _ldg4f(bbase + 4 * a4, rb)
    rn[0] = I32(-1)
    rn[1] = I32(-1)
    if (a4 - 1 >= elo) and (a4 - 1 < ehi) and (a4 - 1 >= 0):
        rn[0] = _ldg_i32(pbase + 4 * (a4 - 1))
    if (a4 + 4 >= elo) and (a4 + 4 < ehi) and (a4 + 4 < TOT):
        rn[1] = _ldg_i32(pbase + 4 * (a4 + 4))


@cute.jit
def _sts_pieces(sX, row, c8, x):
    """Split 8 fp32 (TensorSSA) and store the three bf16 pieces at sX[row, 8 c8 .. 8 c8 + 8, piece]."""
    hi, mid, lo = _split3_ssa(x)
    o0 = cute.make_rmem_tensor((8,), BF16)
    o1 = cute.make_rmem_tensor((8,), BF16)
    o2 = cute.make_rmem_tensor((8,), BF16)
    o0.store(hi)
    o1.store(mid)
    o2.store(lo)
    cute.autovec_copy(o0, cute.local_tile(sX[(row, None, 0)], (8,), (c8,)))
    cute.autovec_copy(o1, cute.local_tile(sX[(row, None, 1)], (8,), (c8,)))
    cute.autovec_copy(o2, cute.local_tile(sX[(row, None, 2)], (8,), (c8,)))


def _smem_layout(rows, cols, stages):
    atom = warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BF16, cols), BF16
    )
    return cute.tile_to_shape(atom, (rows, cols, stages), (0, 1, 2))


@cute.jit
def _transpose_view(a: cute.Tensor):
    shape = (a.shape[1], a.shape[0], *a.shape[2:])
    order = (1, 0, *range(2, cute.rank(a)))
    return cute.composition(a, cute.make_ordered_layout(shape, order=order))


def _acc_to_frgA(acc_layout):
    ln = cute.logical_divide(acc_layout, ((None, None, 2), None, None))
    return cute.make_layout(
        (
            (ln.shape[0][0], ln.shape[0][1], ln.shape[0][2][0]),
            ln.shape[1],
            (ln.shape[0][2][1], ln.shape[2]),
        ),
        stride=(
            (ln.stride[0][0], ln.stride[0][1], ln.stride[0][2][0]),
            ln.stride[1],
            (ln.stride[0][2][1], ln.stride[2]),
        ),
    )


@cute.jit
def _swz(rl, c):
    """Element offset of pair (row rl of the warpgroup's 64, column c) in the 64 x 32 fp32 scatter arrays: the 16 float2 slots of a row are XOR-swizzled by the row so the accumulator-layout float2 accesses are conflict-free."""
    return rl * BN + (((c >> 1) ^ ((rl & 3) << 2)) << 1) + (c & 1)


@cute.jit
def _ldg_i32(addr):
    t = cute.make_tensor(
        cute.make_ptr(I32, addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((1,))
    )
    return t[0]


@cute.jit
def _scatter_group(rp, rt, rb, rn, plo, phi, rowoff, sC2w, sAccw, a4, elo, ehi, TOT, lane):
    """Band entries of one group (this lane: pool entries a4 .. a4 + 3, ascending across the lanes of the warp): w = 2^(t c2 + b) per entry, summed per pair and deposited into the warpgroup's smem band sums."""
    pl = rn[0]
    pn = rn[1]
    n = I32(0)
    cur_p = I32(-1)
    cur_w = F32(0.0)
    cur_on = I32(0)
    first_p = I32(-1)
    first_w = F32(0.0)
    v0 = I32(0)
    v3 = I32(0)
    p0 = I32(-1)
    for k in cutlass.range_constexpr(4):
        pk = rp[k]
        vk = _ent_valid(a4, k, elo, ehi, TOT, pk, plo, phi)
        if const_expr(k == 0):
            v0 = I32(1) if vk else I32(0)
            p0 = pk
        if const_expr(k == 3):
            v3 = I32(1) if vk else I32(0)
        if vk:
            off = _swz((pk >> 5) - rowoff, pk & (BN - 1))
            w = cute.math.exp2(rt[k] * sC2w[off] + rb[k], fastmath=True)
            if (cur_on != 0) and (pk == cur_p):
                cur_w = cur_w + w
            else:
                if cur_on != 0:
                    if n == 1:
                        first_p = cur_p
                        first_w = cur_w
                    else:
                        sAccw[_swz((cur_p >> 5) - rowoff, cur_p & (BN - 1))] = cur_w
                cur_p = pk
                cur_w = w
                cur_on = I32(1)
                n = n + 1
        else:
            if cur_on != 0:
                if n == 1:
                    first_p = cur_p
                    first_w = cur_w
                else:
                    sAccw[_swz((cur_p >> 5) - rowoff, cur_p & (BN - 1))] = cur_w
                cur_on = I32(0)
    left_same = (v0 != 0) and (pl == p0)
    right_same = (v3 != 0) and (cur_on != 0) and (pn == cur_p)
    lb4 = lane & 3
    v = F32(0.0)
    f = I32(1)
    if right_same:
        v = cur_w
        if (n == 1) and left_same:
            f = I32(0)
        cur_on = I32(0)
    openf = I32(0)
    if lb4 == 0:
        openf = I32(1) - f
        f = I32(1)
    S = v
    F = f
    oo = openf
    for d in cutlass.range_constexpr(2):
        dd = 1 << d
        S_up = cute.arch.shuffle_sync_up(S, dd)
        F_up = cute.arch.shuffle_sync_up(F, dd)
        O_up = cute.arch.shuffle_sync_up(oo, dd)
        take = (lb4 >= dd) and (F == 0)
        if take:
            S = S + S_up
            oo = oo | O_up
            F = F_up
    S_prev = cute.arch.shuffle_sync_up(S, 1)
    O_prev = cute.arch.shuffle_sync_up(oo, 1)
    if left_same and (not ((n == 1) and right_same)):
        fw = first_w if n >= 2 else cur_w
        fp = first_p if n >= 2 else cur_p
        if n == 1:
            cur_on = I32(0)
        offp = _swz((fp >> 5) - rowoff, fp & (BN - 1))
        if lb4 == 0:
            cute.arch.atomic_add(sAccw.iterator + offp, fw)
        else:
            if O_prev != 0:
                cute.arch.atomic_add(sAccw.iterator + offp, S_prev + fw)
            else:
                sAccw[offp] = S_prev + fw
    else:
        if (n >= 2) and (not left_same):
            sAccw[_swz((first_p >> 5) - rowoff, first_p & (BN - 1))] = first_w
    if cur_on != 0:
        sAccw[_swz((cur_p >> 5) - rowoff, cur_p & (BN - 1))] = cur_w
    if (lb4 == 3) and right_same:
        cute.arch.atomic_add(sAccw.iterator + _swz((cur_p >> 5) - rowoff, cur_p & (BN - 1)), S)


@cute.jit
def _row16_load(xbase, xoff0, sx2, j, q8):
    """Producer: key row j, columns 16 q8 .. 16 q8 + 15 (fp32) as two 8-wide TensorSSA (four 16-byte loads)."""
    rowaddr = xbase + 4 * (xoff0 + Int64(j) * sx2 + 16 * q8)
    return _gld8(rowaddr), _gld8(rowaddr + 32)


@cute.jit
def _row16_split(sX, row, q8, fa, fb):
    """Producer: the 16 staged fp32 of this thread -> bf16 pieces of sX row `row`, columns 16 q8 .."""
    _sts_pieces(sX, row, 2 * q8, fa)
    _sts_pieces(sX, row, 2 * q8 + 1, fb)


def _smem_layout2(rows, cols, stages):
    atom = warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BF16, cols), BF16
    )
    return cute.tile_to_shape(atom, (rows, cols, 3, stages), (0, 1, 2, 3))


@cute.jit
def _issue_qk(tiled_mma_qk, acc, tSrQ, tSrK, s):
    """S = Q K(stage s)^T: 6 piece products x 8 k16 steps, async (committed, not awaited)."""
    warpgroup.fence()
    atom_qk = cute.make_mma_atom(tiled_mma_qk.op)
    atom_qk.set(warpgroup.Field.ACCUMULATE, False)
    for ip in cutlass.range_constexpr(6):
        pa, pb = PAIRS[ip]
        for k in cutlass.range_constexpr(DH // 16):
            cute.gemm(atom_qk, acc, tSrQ[None, None, k, pa], tSrK[None, None, k, pb, s], acc)
            atom_qk.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _cblock(
    b,
    short_envelope,
    acc_S,
    oo0,
    oo1,
    e_beg,
    t_lo,
    li,
    p,
    wg,
    tw,
    r0,
    r1,
    c0,
    epb,
    epbase,
    etbase,
    ebbase,
    ETOT,
    lbbase,
    slb2,
    tiled_mma_qk,
    tiled_mma_pv,
    tSrQ,
    tSrK,
    tOrVt0,
    tOrVt1,
    rP0,
    rP1,
    rP2,
    acc_Op,
    acc_O0,
    acc_O1,
    lsum,
    sC2w,
    sAccw,
    mbar,
    moff,
    scale,
    NS: cutlass.Constexpr,
    NO: cutlass.Constexpr,
):
    """One consumer block b: S = Q K^T, score, band entries, P and P V."""
    tOrVts = (tOrVt0, tOrVt1)
    rPs = (rP0, rP1, rP2)
    acc_Os = (acc_O0, acc_O1)
    lane = tw % 32
    rowoff = (BM // NWG) * wg
    plo = rowoff * BN
    phi = plo + HALF_PAIR
    rl0 = r0 - rowoff
    rl1 = r1 - rowoff
    sstep = Int64(512 - 1024 * wg)
    rLB = cute.make_rmem_tensor((NS,), F32)
    s = b % 2
    ph = (b // 2) % 2
    T = e_beg + t_lo + b
    o0 = oo0
    o1 = oo1
    n0 = oo0
    n1 = oo1
    if b + 1 < short_envelope:
        n0 = moff[li, p, T + 1]
        n1 = moff[li, p, T + 2]
    cute.arch.mbarrier_wait(mbar + 0 + s, ph)
    _issue_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, s)
    tbase = lbbase + 4 * (Int64(T) * slb2)
    for jj in cutlass.range_constexpr(NS // 4):
        for v1 in cutlass.range_constexpr(2):
            e = 2 * v1 + 4 * jj
            rr = r1 if v1 == 1 else r0
            _ldg2(
                tbase + 4 * (Int64(rr) * BN + c0 + 8 * jj),
                cute.make_tensor(rLB.iterator + e, cute.make_layout(2)),
            )
    a4 = ((epb + o0) & ~Int64(3)) + 4 * Int64(tw)
    if wg == 1:
        a4 = ((epb + o1 + 3) & ~Int64(3)) - 512 + 4 * Int64(tw)
    elo = epb + o0
    ehi = epb + o1
    rpA = cute.make_rmem_tensor((4,), I32)
    rtA = cute.make_rmem_tensor((4,), F32)
    rbA = cute.make_rmem_tensor((4,), F32)
    rnA = cute.make_rmem_tensor((2,), I32)
    _ent_load(epbase, etbase, ebbase, a4, elo, ehi, ETOT, rpA, rtA, rbA, rnA)
    warpgroup.wait_group(0)
    cute.arch.mbarrier_arrive(mbar + 2 + s)
    if b == 0:
        if wg == 0:
            cute.arch.barrier_arrive(barrier_id=5, number_of_threads=NT)
        else:
            cute.arch.barrier(barrier_id=5, number_of_threads=NT)
    big = False
    for e in cutlass.range_constexpr(NS):
        xv = acc_S[e] * scale
        acc_S[e] = xv
        big = big | (xv > CAP_KNEE) | (xv < -CAP_KNEE)
    if cute.arch.vote_any_sync(big):
        for e in cutlass.range_constexpr(NS):
            acc_S[e] = _cap(acc_S[e])
    for jj in cutlass.range_constexpr(NS // 4):
        for v1 in cutlass.range_constexpr(2):
            e = 2 * v1 + 4 * jj
            rl = rl1 if v1 == 1 else rl0
            off = _swz(rl, c0 + 8 * jj)
            c2a = acc_S[e] * LOG2E
            c2b = acc_S[e + 1] * LOG2E
            v2 = cute.make_rmem_tensor((2,), F32)
            v2[0] = c2a
            v2[1] = c2b
            cute.autovec_copy(v2, cute.make_tensor(sC2w.iterator + off, cute.make_layout(2)))
            z2 = cute.make_rmem_tensor((2,), F32)
            z2.fill(0.0)
            cute.autovec_copy(z2, cute.make_tensor(sAccw.iterator + off, cute.make_layout(2)))
            acc_S[e] = cute.math.exp2(c2a + rLB[e], fastmath=True)
            acc_S[e + 1] = cute.math.exp2(c2b + rLB[e + 1], fastmath=True)
    cute.arch.barrier(barrier_id=3 + wg, number_of_threads=128)
    anyact = False
    for kk in cutlass.range_constexpr(4):
        anyact = anyact | _ent_valid(a4, kk, elo, ehi, ETOT, rpA[kk], plo, phi)
    while cute.arch.vote_any_sync(anyact):
        a4n = a4 + sstep
        rpB = cute.make_rmem_tensor((4,), I32)
        rtB = cute.make_rmem_tensor((4,), F32)
        rbB = cute.make_rmem_tensor((4,), F32)
        rnB = cute.make_rmem_tensor((2,), I32)
        _ent_load(epbase, etbase, ebbase, a4n, elo, ehi, ETOT, rpB, rtB, rbB, rnB)
        _scatter_group(rpA, rtA, rbA, rnA, plo, phi, rowoff, sC2w, sAccw, a4, elo, ehi, ETOT, lane)
        a4 = a4n
        anyact = False
        for kk in cutlass.range_constexpr(4):
            rpA[kk] = rpB[kk]
            rtA[kk] = rtB[kk]
            rbA[kk] = rbB[kk]
            anyact = anyact | _ent_valid(a4, kk, elo, ehi, ETOT, rpB[kk], plo, phi)
        rnA[0] = rnB[0]
        rnA[1] = rnB[1]
    cute.arch.barrier(barrier_id=3 + wg, number_of_threads=128)
    for jj in cutlass.range_constexpr(NS // 4):
        for v1 in cutlass.range_constexpr(2):
            e = 2 * v1 + 4 * jj
            rl = rl1 if v1 == 1 else rl0
            off = _swz(rl, c0 + 8 * jj)
            bs = cute.make_rmem_tensor((2,), F32)
            cute.autovec_copy(cute.make_tensor(sAccw.iterator + off, cute.make_layout(2)), bs)
            for v0 in cutlass.range_constexpr(2):
                pv = acc_S[e + v0] + bs[v0]
                acc_S[e + v0] = pv
                lsum[v1] = lsum[v1] + pv
    hiP, midP, loP = _split3_ssa(cute.make_tensor(acc_S.iterator, cute.make_layout(NS)).load())
    cute.make_tensor(rP0.iterator, cute.make_layout(NS)).store(hiP)
    cute.make_tensor(rP1.iterator, cute.make_layout(NS)).store(midP)
    cute.make_tensor(rP2.iterator, cute.make_layout(NS)).store(loP)
    cute.arch.mbarrier_wait(mbar + 4 + s, ph)
    for hv in cutlass.range_constexpr(2):
        warpgroup.fence()
        atom_pv = cute.make_mma_atom(tiled_mma_pv.op)
        atom_pv.set(warpgroup.Field.ACCUMULATE, False)
        for ip in cutlass.range_constexpr(6):
            pa, pb = PAIRS[ip]
            for k in cutlass.range_constexpr(BN // 16):
                cute.gemm(
                    atom_pv,
                    acc_Op,
                    rPs[pa][None, None, k],
                    tOrVts[hv][None, None, k, pb, s],
                    acc_Op,
                )
                atom_pv.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        if const_expr(hv == 1):
            cute.arch.mbarrier_arrive(mbar + 6 + s)
        for u in cutlass.range_constexpr(NO):
            acc_Os[hv][u] = acc_Os[hv][u] + acc_Op[u]
    return n0, n1


@cute.kernel
def _pd_kernel(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mam: cute.Tensor,
    mrp: cute.Tensor,
    mcol: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    scale: F32,
    tiled_mma_qk: cute.TiledMma,
    tiled_mma_pv: cute.TiledMma,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    NSPL: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bxs, h, z = cute.arch.block_idx()
    bx = bxs // NSPL
    sp = bxs % NSPL
    P = mq.shape[1]
    li = z // P
    p = z % P
    NR = mq.shape[3]
    CAPE = mpair.shape[2]
    rbase = bx * BM
    wg = cute.arch.make_warp_uniform(tidx // 128)

    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(BF16, sQ_layout.outer, 1024, sQ_layout.inner)
    sK = smem.allocate_tensor(BF16, sK_layout.outer, 1024, sK_layout.inner)
    sV = smem.allocate_tensor(BF16, sK_layout.outer, 1024, sK_layout.inner)
    sC2 = smem.allocate_tensor(F32, cute.make_layout((NWG * SW,)), 16)
    sAcc = smem.allocate_tensor(F32, cute.make_layout((NWG * SW,)), 16)
    mbar = smem.allocate_array(Int64, 8)
    sVt = _transpose_view(sV)

    e_beg = mrp[li, p, bx]
    cnt = mrp[li, p, bx + 1] - e_beg
    t_lo = (sp * cnt) // NSPL
    t_hi = ((sp + 1) * cnt) // NSPL
    short_envelope = t_hi - t_lo

    if tidx == 0:
        for s in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(mbar + 0 + s, 128)
            cute.arch.mbarrier_init(mbar + 2 + s, NT)
            cute.arch.mbarrier_init(mbar + 4 + s, 128)
            cute.arch.mbarrier_init(mbar + 6 + s, NT)
    cute.arch.mbarrier_init_fence()

    if tidx < NT:
        c8 = tidx % 16
        rq = tidx // 16
        qbase = mq.iterator.toint()
        qoff0 = Int64(li) * mq.stride[0] + Int64(p) * mq.stride[1] + Int64(h) * mq.stride[2]
        sq3 = Int64(mq.stride[3])
        for it in cutlass.range_constexpr(BM * DH // (8 * NT)):
            r = rq + 16 * it
            qi = rbase + r
            qi = qi if qi < NR else NR - 1
            _sts_pieces(sQ, r, c8, _gld8(qbase + 4 * (qoff0 + Int64(qi) * sq3 + 8 * c8)))
        cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.barrier()

    if wg == NWG:
        cute.arch.warpgroup_reg_dealloc(PRODUCER_REGS)
        ptid = tidx - NT
        pr = ptid // 8
        q8 = ptid % 8
        kbase = mk.iterator.toint()
        vbase = mv.iterator.toint()
        koff0 = Int64(li) * mk.stride[0] + Int64(p) * mk.stride[1] + Int64(h) * mk.stride[2]
        voff0 = Int64(li) * mv.stride[0] + Int64(p) * mv.stride[1] + Int64(h) * mv.stride[2]
        sk3 = Int64(mk.stride[3])
        sv3 = Int64(mv.stride[3])
        if short_envelope > 0:
            col = mcol[li, p, e_beg + t_lo]
            jc0 = col * BN + pr
            jc0 = jc0 if jc0 < NR else NR - 1
            jc1 = col * BN + 16 + pr
            jc1 = jc1 if jc1 < NR else NR - 1
            cur_a, cur_b = _row16_load(kbase, koff0, sk3, jc0, q8)
            for b in cutlass.range(short_envelope, unroll=1):
                t = t_lo + b
                s = b % 2
                n2 = b // 2
                jn0 = jc0
                jn1 = jc1
                if b + 1 < short_envelope:
                    coln = mcol[li, p, e_beg + t + 1]
                    jn0 = coln * BN + pr
                    jn0 = jn0 if jn0 < NR else NR - 1
                    jn1 = coln * BN + 16 + pr
                    jn1 = jn1 if jn1 < NR else NR - 1
                (jc0, jc1)
                nxt_a, nxt_b = _row16_load(kbase, koff0, sk3, jc1, q8)
                if n2 > 0:
                    cute.arch.mbarrier_wait(mbar + 2 + s, (n2 - 1) % 2)
                _row16_split(sK[(None, None, None, s)], pr, q8, cur_a, cur_b)
                cur_a, cur_b = _row16_load(vbase, voff0, sv3, jc0, q8)
                _row16_split(sK[(None, None, None, s)], 16 + pr, q8, nxt_a, nxt_b)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(mbar + 0 + s)
                nxt_a, nxt_b = _row16_load(vbase, voff0, sv3, jc1, q8)
                if n2 > 0:
                    cute.arch.mbarrier_wait(mbar + 6 + s, (n2 - 1) % 2)
                _row16_split(sV[(None, None, None, s)], pr, q8, cur_a, cur_b)
                cur_a, cur_b = _row16_load(kbase, koff0, sk3, jn0, q8)
                _row16_split(sV[(None, None, None, s)], 16 + pr, q8, nxt_a, nxt_b)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(mbar + 4 + s)
                jc0 = jn0
                jc1 = jn1
    else:
        cute.arch.warpgroup_reg_alloc(CONSUMER_REGS)
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        thr_mma_pv = tiled_mma_pv.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(wg * 128)
        wg_mma_pv = tiled_mma_pv.get_slice(wg * 128)
        tSrQ = tiled_mma_qk.make_fragment_A(wg_mma_qk.partition_A(sQ))
        tSrK = tiled_mma_qk.make_fragment_B(wg_mma_qk.partition_B(sK))
        tOrVt0 = tiled_mma_pv.make_fragment_B(
            wg_mma_pv.partition_B(cute.local_tile(sVt, (DH // 2, BN, 3, 2), (0, 0, 0, 0)))
        )
        tOrVt1 = tiled_mma_pv.make_fragment_B(
            wg_mma_pv.partition_B(cute.local_tile(sVt, (DH // 2, BN, 3, 2), (1, 0, 0, 0)))
        )
        (tOrVt0, tOrVt1)
        tScS = thr_mma_qk.partition_C(cute.make_identity_tensor((BM, BN)))
        tOcO = thr_mma_pv.partition_C(cute.make_identity_tensor((BM, DH // 2)))
        acc_S = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((BM, BN)), F32)
        acc_O0 = cute.make_rmem_tensor(tiled_mma_pv.partition_shape_C((BM, DH // 2)), F32)
        acc_O1 = cute.make_rmem_tensor(tiled_mma_pv.partition_shape_C((BM, DH // 2)), F32)
        acc_Os = (acc_O0, acc_O1)
        acc_Op = cute.make_rmem_tensor(tiled_mma_pv.partition_shape_C((BM, DH // 2)), F32)
        frgA_layout = _acc_to_frgA(acc_S.layout)
        rP0 = cute.make_rmem_tensor(frgA_layout, BF16)
        rP1 = cute.make_rmem_tensor(frgA_layout, BF16)
        rP2 = cute.make_rmem_tensor(frgA_layout, BF16)
        (rP0, rP1, rP2)
        NS = cute.size(acc_S)
        NO = cute.size(acc_O0)
        sC2w = cute.make_tensor(sC2.iterator + wg * SW, cute.make_layout((SW,)))
        sAccw = cute.make_tensor(sAcc.iterator + wg * SW, cute.make_layout((SW,)))

        tw = tidx % 128
        lbbase = mlb.iterator.toint() + 4 * (Int64(li) * mlb.stride[0] + Int64(p) * mlb.stride[1])
        slb2 = Int64(mlb.stride[2])
        r0 = tScS[0][0]
        r1 = tScS[2][0]
        c0 = tScS[0][1]
        epb = Int64(li) * mpair.stride[0] + Int64(p) * mpair.stride[1]
        epbase = mpair.iterator.toint()
        etbase = mt.iterator.toint()
        ebbase = mb.iterator.toint()
        ETOT = Int64(mpair.shape[0]) * Int64(mpair.shape[1]) * Int64(CAPE)

        acc_O0.fill(0.0)
        acc_O1.fill(0.0)
        lsum = cute.make_rmem_tensor((2,), F32)
        lsum.fill(0.0)
        oo0 = Int64(0)
        oo1 = Int64(0)
        if short_envelope > 0:
            oo0 = moff[li, p, e_beg + t_lo]
            oo1 = moff[li, p, e_beg + t_lo + 1]
        for b in cutlass.range(short_envelope, unroll=1):
            oo0, oo1 = _cblock(
                b,
                short_envelope,
                acc_S,
                oo0,
                oo1,
                e_beg,
                t_lo,
                li,
                p,
                wg,
                tw,
                r0,
                r1,
                c0,
                epb,
                epbase,
                etbase,
                ebbase,
                ETOT,
                lbbase,
                slb2,
                tiled_mma_qk,
                tiled_mma_pv,
                tSrQ,
                tSrK,
                tOrVt0,
                tOrVt1,
                rP0,
                rP1,
                rP2,
                acc_Op,
                acc_O0,
                acc_O1,
                lsum,
                sC2w,
                sAccw,
                mbar,
                moff,
                scale,
                NS,
                NO,
            )

        if const_expr(NSPL > 1):
            for rs in cutlass.range_constexpr(2):
                lt = lsum[rs]
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
                r = rbase + tScS[2 * rs][0]
                if tidx % 4 == 0:
                    if r < NR:
                        mpl[z, h, sp, r] = lt
            for hv in cutlass.range_constexpr(2):
                for e2 in cutlass.range_constexpr(NO // 2):
                    e = 2 * e2
                    r = rbase + tOcO[e][0]
                    col = tOcO[e][1] + (DH // 2) * hv
                    if r < NR:
                        o2 = cute.make_rmem_tensor((2,), F32)
                        o2[0] = acc_Os[hv][e]
                        o2[1] = acc_Os[hv][e + 1]
                        cute.autovec_copy(
                            o2, cute.local_tile(mpo[z, h, sp, r, None], (2,), (col // 2,))
                        )
        else:
            _finish(acc_O0, acc_O1, lsum, tScS, tOcO, mam, mo, mlse, li, p, h, rbase, NR, tidx, NO)


@cute.jit
def _finish(
    acc_O0,
    acc_O1,
    lsum,
    tScS,
    tOcO,
    mam,
    mo,
    mlse,
    li,
    p,
    h,
    rbase,
    NR,
    tidx,
    NO: cutlass.Constexpr,
):
    scl = cute.make_rmem_tensor((2,), F32)
    for rs in cutlass.range_constexpr(2):
        lt = lsum[rs]
        lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
        lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
        r = rbase + tScS[2 * rs][0]
        live = False
        if r < NR:
            live = mam[p, r] > 0
        anyv = live and (lt > 0.0)
        scl[rs] = (1.0 / lt) if anyv else F32(0.0)
        if tidx % 4 == 0:
            if r < NR:
                mlse[li, p, h, r] = cute.math.log(lt) if anyv else F32(0.0)
    acc_Os = (acc_O0, acc_O1)
    for hv in cutlass.range_constexpr(2):
        for e2 in cutlass.range_constexpr(NO // 2):
            e = 2 * e2
            r = rbase + tOcO[e][0]
            col = tOcO[e][1] + (DH // 2) * hv
            rs = (e // 2) % 2
            if r < NR:
                o2 = cute.make_rmem_tensor((2,), F32)
                o2[0] = acc_Os[hv][e] * scl[rs]
                o2[1] = acc_Os[hv][e + 1] * scl[rs]
                cute.autovec_copy(o2, cute.local_tile(mo[li, p, r, h, None], (2,), (col // 2,)))


@cute.kernel
def _combine_kernel(
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    mam: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    NSPL: cutlass.Constexpr,
):
    """(row, head): O = sum_s O_s, l = sum_s l_s in split order; o = O / l, lse = ln l (0 on padding rows)."""
    tidx, _, _ = cute.arch.thread_idx()
    bx, h, z = cute.arch.block_idx()
    P = mo.shape[1]
    li = z // P
    p = z % P
    NR = mo.shape[2]
    r = bx * 8 + tidx // 32
    d4 = tidx % 32
    if r < NR:
        lt = F32(0.0)
        acc = cute.make_rmem_tensor((4,), F32)
        acc.fill(0.0)
        for s in cutlass.range_constexpr(NSPL):
            lt = lt + mpl[z, h, s, r]
            fr = cute.make_rmem_tensor((4,), F32)
            cute.autovec_copy(cute.local_tile(mpo[z, h, s, r, None], (4,), (d4,)), fr)
            for c in cutlass.range_constexpr(4):
                acc[c] = acc[c] + fr[c]
        live = mam[p, r] > 0
        anyv = live and (lt > 0.0)
        sc = (1.0 / lt) if anyv else F32(0.0)
        o4 = cute.make_rmem_tensor((4,), F32)
        for c in cutlass.range_constexpr(4):
            o4[c] = acc[c] * sc
        cute.autovec_copy(o4, cute.local_tile(mo[li, p, r, h, None], (4,), (d4,)))
        if d4 == 0:
            mlse[li, p, h, r] = cute.math.log(lt) if anyv else F32(0.0)


@cute.jit
def _host(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mam: cute.Tensor,
    mrp: cute.Tensor,
    mcol: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mo: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    scale: F32,
    stream: cuda.CUstream,
    NSPL: cutlass.Constexpr,
):
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(
        BF16, BF16, OperandMajorMode.K, OperandMajorMode.K, F32, (NWG, 1, 1), (64, BN)
    )
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        OperandMajorMode.MN,
        F32,
        (NWG, 1, 1),
        (64, DH // 2),
        a_source=warpgroup.OperandSource.RMEM,
    )
    sQ_layout = _smem_layout(BM, DH, 3)
    sK_layout = _smem_layout2(BN, DH, 2)
    NL = mq.shape[0]
    P = mq.shape[1]
    HD = mq.shape[2]
    NR = mq.shape[3]
    TR = (NR + BM - 1) // BM
    _pd_kernel(
        mq,
        mk,
        mv,
        mam,
        mrp,
        mcol,
        mlb,
        moff,
        mpair,
        mt,
        mb,
        mo,
        mlse,
        mpo,
        mpl,
        scale,
        tiled_mma_qk,
        tiled_mma_pv,
        sQ_layout,
        sK_layout,
        NSPL,
    ).launch(grid=(TR * NSPL, HD, NL * P), block=(NTH, 1, 1), stream=stream, min_blocks_per_mp=1)
    if const_expr(NSPL > 1):
        _combine_kernel(mpo, mpl, mam, mo, mlse, NSPL).launch(
            grid=((NR + 7) // 8, HD, NL * P), block=(256, 1, 1), stream=stream
        )


_COMPILED = {}


def _ct(t, ld):
    return from_dlpack(t.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=ld)


def _sm_count(dev):
    return torch.cuda.get_device_properties(dev).multi_processor_count


def _pick_nspl(ctas: int, sms: int) -> int:
    if ctas >= sms:
        return 1
    return min(range(1, 17), key=lambda n: ((ctas * n + sms - 1) // sms) / n * (1.0 + 0.03 * n))


def setup(context):
    """Untimed, once per workload: the split-combine workspace (partial O / row sums), sized from the axes."""
    ax = context["axes"]
    dev = torch.device(context["device"])
    nl, p_, n, hd = int(ax["NL"]), int(ax["P"]), int(ax["N"]), int(ax["HD"])
    tr = (n + BM - 1) // BM
    nspl = _pick_nspl(tr * hd * p_ * nl, _sm_count(dev))
    if nspl > 1:
        mpo = torch.empty((nl * p_, hd, nspl, n, DH), dtype=torch.float32, device=dev)
        mpl = torch.empty((nl * p_, hd, nspl, n), dtype=torch.float32, device=dev)
    else:
        mpo = torch.empty((1, 1, 1, 1, DH), dtype=torch.float32, device=dev)
        mpl = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=dev)
    st = {"nspl": nspl, "mpo": mpo, "mpl": mpl, "nl": nl, "p": p_, "n": n, "hd": hd}
    return {"state": st, "input_buffers": {}}


def run(
    q,
    k,
    v,
    pos,
    cell,
    amask,
    sid,
    params,
    tile_rowptr,
    tile_cols,
    pt_rowptr,
    pt_cols,
    pt_lb,
    pt_off,
    pt_pair,
    pt_t,
    pt_b,
    pt_counts,
    scale,
    delta,
    periodic,
    layout,
    state,
    o,
    lse,
):
    if int(periodic) != 1:
        raise NotImplementedError("pd_sm90: periodic tile-table rows only (periodic == 1)")
    nl, p_, hd, n, dh = (int(x) for x in q.shape)
    if dh != DH or q.stride(4) != 1 or k.stride(4) != 1 or v.stride(4) != 1:
        raise ValueError("pd_sm90: head_dim 128 with unit last stride expected")
    st = state
    nspl = int(st["nspl"])
    if (st["nl"], st["p"], st["n"], st["hd"]) != (nl, p_, n, hd):
        raise ValueError("pd_sm90: setup state does not match the call's shapes")
    args = (
        _ct(q, 4),
        _ct(k, 4),
        _ct(v, 4),
        _ct(amask, 1),
        _ct(pt_rowptr, 2),
        _ct(pt_cols, 2),
        _ct(pt_lb, 4),
        _ct(pt_off, 2),
        _ct(pt_pair, 2),
        _ct(pt_t, 2),
        _ct(pt_b, 2),
        _ct(o, 4),
        _ct(lse, 3),
        _ct(st["mpo"], 4),
        _ct(st["mpl"], 3),
    )
    sc = F32(float(scale))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (nspl,)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(_host, *args, sc, stream, nspl)
        _COMPILED[key] = fn
    fn(*args, sc, stream)
