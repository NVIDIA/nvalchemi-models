# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint32, const_expr
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims
from cutlass.utils import LayoutEnum

F32 = Float32
I32 = Int32
BF16 = BFloat16
DH = 128
BM = 128
CT = 32
BN = 64
NWG = 2
NT = 128 * NWG
NTH = NT + 128
KST = 2
KST_LONG = 3
FQ_UNEVEN = 50
FQ_UNEVEN_LONG = 49
FQ_UNEVEN3 = 48
NBOX = 4 * KST
CONSUMER_REGS = 232
PRODUCER_REGS = 40
PREP_T = 256
PREP_T_SPARSE = 128
LBPF = True
V_RELEASE_LATE = True
INVAL_AT_EXIT = 0
NWIN_DENSE = 2
PFD = 1
FINALIZE_IN_KERNEL = False
CAP_KNEE = 8.0
CAP_W = 2.0
LOG2E = 1.4426950408889634
EMPTY = -1e30
GRP_W = 16
SCR = 32
HEAD_BIT = 1 << 13
TAIL_BIT = 1 << 14
BOX_BYTES = CT * 64 * 2
STAGE_BYTES = 4 * BOX_BYTES
LB_BYTES = BM * CT * 4
REC_PAD = 1024


@cute.jit
def _fmax(a, b):
    return a if a > b else b


@cute.jit
def _tanh_pos(y):
    return 1.0 - 2.0 * cute.arch.rcp_approx(cute.math.exp2(2.0 * y * LOG2E, fastmath=True) + 1.0)


@cute.jit
def _cap(x):
    a = x if x >= 0.0 else -x
    mag = CAP_KNEE + CAP_W * _tanh_pos((a - CAP_KNEE) * (1.0 / CAP_W))
    sat = mag if x > 0.0 else -mag
    return x if a <= CAP_KNEE else sat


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
def _lb_issue(rlb, lbrow0, lbrow1, lbts, g0x, has1, tScS, NS: cutlass.Constexpr):
    tb = Int64(g0x) * lbts
    lbr = cute.make_rmem_tensor((4,), Int64)
    lbr[0] = lbrow0 + tb
    lbr[1] = lbrow1 + tb
    lbr[2] = lbr[0] + lbts
    lbr[3] = lbr[1] + lbts
    for e2 in cutlass.range_constexpr(NS // 2):
        e = 2 * e2
        col = tScS[e][1]
        s_ = e2 // (NS // 4)
        dl = cute.make_tensor(rlb.iterator + e, cute.make_layout(2))
        lsrc = cute.make_tensor(
            cute.make_ptr(
                F32,
                lbr[2 * s_ + e2 % 2] + 4 * (col - CT * s_),
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            cute.make_layout((2,)),
        )
        if const_expr(s_ == 0):
            cute.autovec_copy(lsrc, dl)
        elif has1:
            cute.autovec_copy(lsrc, dl)
        else:
            rlb[e] = F32(EMPTY)
            rlb[e + 1] = F32(EMPTY)


@cute.jit
def _lb_lds(rlb, sLB, slot0, has1, tScS, NS: cutlass.Constexpr, DUMMY: cutlass.Constexpr):
    for e2 in cutlass.range_constexpr(NS // 2):
        e = 2 * e2
        r = tScS[e][0]
        col = tScS[e][1]
        s_ = e2 // (NS // 4)
        dl = cute.make_tensor(rlb.iterator + e, cute.make_layout(2))
        src = cute.local_tile(sLB[r, None, slot0 + s_], (2,), ((col - CT * s_) // 2,))
        if const_expr(s_ == 0 or DUMMY):
            cute.autovec_copy(src, dl)
        elif has1:
            cute.autovec_copy(src, dl)
        else:
            rlb[e] = F32(EMPTY)
            rlb[e + 1] = F32(EMPTY)


@cute.jit
def _win_load(wb0, wb1, n0, vl, off: cutlass.Constexpr):
    p = wb0 if vl + off < n0 else wb1
    rf = cute.make_rmem_tensor((2,), F32)
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(F32, p + 8 * off, cute.AddressSpace.gmem, assumed_align=8),
            cute.make_layout((2,)),
        ),
        rf,
    )
    ru = cute.recast_tensor(rf, Uint32)
    return (ru[0], rf[1])


@cute.jit
def _win_load_gm(lbase, off: cutlass.Constexpr):
    rf = cute.make_rmem_tensor((2,), F32)
    cute.autovec_copy(
        cute.make_tensor(
            cute.make_ptr(F32, lbase + 8 * off, cute.AddressSpace.gmem, assumed_align=8),
            cute.make_layout((2,)),
        ),
        rf,
    )
    ru = cute.recast_tensor(rf, Uint32)
    return (ru[0], rf[1])


@cute.jit
def _scan_windows(
    sCf,
    t1,
    t1u,
    lane,
    w,
    ntot,
    n0,
    cval,
    pend,
    pn0,
    tn0,
    bn0,
    pn1,
    tn1,
    bn1,
    pn2,
    tn2,
    bn2,
    pn3,
    tn3,
    bn3,
    NW: cutlass.Constexpr,
):
    ins = (pn0, pn1, pn2, pn3)
    tts = (tn0, tn1, tn2, tn3)
    bbs = (bn0, bn1, bn2, bn3)
    tvs = []
    hds = []
    hms = []
    wds = []
    tls = []
    tlm = []
    lng = False
    le = (Int32(2) << lane) - 1
    for u in cutlass.range_constexpr(NW):
        v = w + 32 * u + lane
        live = v < ntot
        info = ins[u]
        wd = info & Int32(BM * BN - 1) ^ (Int32(0) if v < n0 else Int32(BM * CT))
        wd = wd if live else wdd  # noqa: F821
        t1u[0] = sCf[wd]
        tv = cute.math.exp2(tts[u] * t1[0] + bbs[u], fastmath=True)
        tv = tv if live else F32(0.0)
        hm = cute.arch.vote_ballot_sync((lane == 0) | (v >= ntot) | (info & Int32(HEAD_BIT) != 0))
        hd = 31 - Int32(cute.arch.clz(hm & le))
        lng = lng | (lane - hd >= 4)
        tvs.append(tv)
        hds.append(hd)
        hms.append(hm)
        wds.append(wd)
        tl = live & (info & Int32(TAIL_BIT) != 0)
        tls.append(tl)
        tlm.append(cute.arch.vote_ballot_sync(tl))
    for d in cutlass.range_constexpr(2):
        dd = 1 << d
        for u in cutlass.range_constexpr(NW):
            tu = cute.arch.shuffle_sync_up(tvs[u], dd)
            tvs[u] = tvs[u] + (tu if lane >= hds[u] + dd else F32(0.0))
    if cute.arch.vote_any_sync(lng):
        for d in cutlass.range_constexpr(2, 5):
            dd = 1 << d
            for u in cutlass.range_constexpr(NW):
                tu = cute.arch.shuffle_sync_up(tvs[u], dd)
                tvs[u] = tvs[u] + (tu if lane >= hds[u] + dd else F32(0.0))
    cute.arch.sync_warp()
    t31 = []
    for u in cutlass.range_constexpr(NW):
        t31.append(cute.arch.shuffle_sync(tvs[u], 31))  # noqa: PERF401
    for u in cutlass.range_constexpr(NW):
        cin = cval if pend != 0 else F32(0.0)
        tv = tvs[u] + (cin if hds[u] == 0 else F32(0.0))
        if tls[u]:
            t1[0] = tv
            sCf[wds[u]] = t1u[0]
        cval = t31[u] + (cin if hms[u] >> 1 == 0 else F32(0.0))
        pend = Int32(1) if tlm[u] & Uint32(2147483648) == Uint32(0) else Int32(0)
    return (cval, pend)


@cute.jit
def _lbword(rr, c):
    sr = ((rr & 3) << 1) + (rr >> 2 & 1) + (rr >> 3 << 3)
    return (sr << 5) + ((c >> 2 ^ sr & 7) << 2 | c & 3)


@cute.jit
def _scores_core(
    acc_S,
    rlb,
    sLB,
    slot0,
    has1,
    sC,
    tScS,
    scale,
    sl2,
    capx,
    mref2,
    ntot,
    NS: cutlass.Constexpr,
    RAW_CAP: cutlass.Constexpr,
    DUMMY: cutlass.Constexpr,
):
    acc_Su = cute.recast_tensor(acc_S, Uint32)  # noqa: F841
    if const_expr(RAW_CAP):
        mx = [cute.math.absf(acc_S[e]) for e in range(16)]
        for e in cutlass.range_constexpr(16, NS):
            mx[e % 16] = cute.arch.fmax(mx[e % 16], cute.math.absf(acc_S[e]))
        for i in cutlass.range_constexpr(8):
            mx[i] = cute.arch.fmax(mx[2 * i], mx[2 * i + 1])
        for i in cutlass.range_constexpr(4):
            mx[i] = cute.arch.fmax(mx[2 * i], mx[2 * i + 1])
        for i in cutlass.range_constexpr(2):
            mx[i] = cute.arch.fmax(mx[2 * i], mx[2 * i + 1])
        mxa = cute.arch.fmax(mx[0], mx[1])
        if cute.arch.vote_any_sync(mxa > capx):
            for e in cutlass.range_constexpr(NS):
                acc_S[e] = _cap(acc_S[e] * scale) * LOG2E - mref2
        else:
            for e in cutlass.range_constexpr(NS):
                acc_S[e] = acc_S[e] * sl2 - mref2
    else:
        big = False
        for e in cutlass.range_constexpr(NS):
            xv = acc_S[e] * scale
            acc_S[e] = xv
            big = big | (xv > CAP_KNEE) | (xv < -CAP_KNEE)
        if cute.arch.vote_any_sync(big):
            for e in cutlass.range_constexpr(NS):
                acc_S[e] = _cap(acc_S[e])
        for e in cutlass.range_constexpr(NS):
            acc_S[e] = acc_S[e] * LOG2E - mref2
    if const_expr(RAW_CAP):
        for e2 in cutlass.range_constexpr(NS // 2):
            e = 2 * e2
            r = tScS[e][0]
            col = tScS[e][1]
            s_ = e2 // (NS // 4)
            lb2 = cute.make_rmem_tensor((2,), F32)
            lbv = cute.local_tile(sLB[r, None, slot0 + s_], (2,), ((col - CT * s_) // 2,))
            if const_expr(s_ == 0 or DUMMY):
                cute.autovec_copy(lbv, lb2)
            elif has1:
                cute.autovec_copy(lbv, lb2)
            else:
                lb2[0] = F32(EMPTY)
                lb2[1] = F32(EMPTY)
            if ntot > 0:
                cute.autovec_copy(cute.make_tensor(acc_S.iterator + e, cute.make_layout(2)), lbv)
            acc_S[e] = cute.math.exp2(acc_S[e] + lb2[0], fastmath=True)
            acc_S[e + 1] = cute.math.exp2(acc_S[e + 1] + lb2[1], fastmath=True)
    else:
        for e in cutlass.range_constexpr(NS):
            acc_S[e] = cute.math.exp2(acc_S[e] + rlb[e], fastmath=True)


@cute.jit
def _scan_windows3(
    sCf,
    t1,
    t1u,
    lane,
    w,
    ntot,
    n0,
    cval,
    wp,
    wb,
    wdd,
    NW: cutlass.Constexpr,
    MASK: cutlass.Constexpr,
    GM: cutlass.Constexpr,
):
    le = (Int32(2) << lane) - 1
    tva_ = []
    tvb_ = []
    tvc_ = []
    has_ = []
    hbs_ = []
    hcs_ = []
    wda_ = []
    wdb_ = []
    wdc_ = []
    tla_ = []
    tlb_ = []
    tlc_ = []
    dls_ = []
    c0_ = []
    lng = False
    for u in cutlass.range_constexpr(NW):
        tvs3 = []
        hds3 = []
        wds3 = []
        tls3 = []
        for q in cutlass.range_constexpr(3):
            v = w + 96 * u + 3 * lane + q
            w0 = wp[3 * u + q]
            info = Int32(w0 & Uint32(65535))
            if const_expr(GM):
                wd = info & Int32(BM * BN - 1)
            else:
                wd = info & Int32(BM * BN - 1) ^ (Int32(0) if v < n0 else Int32(BM * CT))
            if const_expr(MASK and u == NW - 1):
                live = v < ntot
                wd = wd if live else wdd
            t1u[0] = sCf[wd]
            tq = F32(Uint16(w0 >> Uint32(16))) * (1.0 / 65535.0)
            tv = cute.math.exp2(tq * t1[0] + wb[3 * u + q], fastmath=True)
            hh = info & Int32(HEAD_BIT) != 0
            tl = info & Int32(TAIL_BIT) != 0
            if const_expr(MASK and u == NW - 1):
                tv = tv if live else F32(0.0)
                hh = hh | (v >= ntot)
                tl = tl & live
            tvs3.append(tv)
            hds3.append(hh)
            wds3.append(wd)
            tls3.append(tl)
        hm = cute.arch.vote_ballot_sync(hds3[0] | hds3[1] | hds3[2])
        hd = 31 - Int32(cute.arch.clz(hm & le | Int32(1)))
        dl = lane - hd
        c0_.append(hm & Int32(1) == 0)
        tva_.append(tvs3[0])
        tvb_.append(tvs3[1])
        tvc_.append(
            tvs3[2] + (F32(0.0) if hds3[2] else tvs3[1] + (F32(0.0) if hds3[1] else tvs3[0]))
        )
        has_.append(hds3[0])
        hbs_.append(hds3[1])
        hcs_.append(hds3[2])
        wda_.append(wds3[0])
        wdb_.append(wds3[1])
        wdc_.append(wds3[2])
        tla_.append(tls3[0])
        tlb_.append(tls3[1])
        tlc_.append(tls3[2])
        dls_.append(dl)
        lng = lng | (dl >= 2)
    for u in cutlass.range_constexpr(NW):
        tu = cute.arch.shuffle_sync_up(tvc_[u], 1)
        tvc_[u] = tvc_[u] + (tu if dls_[u] >= 1 else F32(0.0))
    if cute.arch.vote_any_sync(lng):
        for d in cutlass.range_constexpr(1, 5):
            dd = 1 << d
            for u in cutlass.range_constexpr(NW):
                tu = cute.arch.shuffle_sync_up(tvc_[u], dd)
                tvc_[u] = tvc_[u] + (tu if dls_[u] >= dd else F32(0.0))
    cute.arch.sync_warp()
    for u in cutlass.range_constexpr(NW):
        cin = cval
        sc = tvc_[u] + (cin if (dls_[u] == lane) & c0_[u] else F32(0.0))
        sprev = cute.arch.shuffle_sync_up(sc, 1)
        prev = cin if lane == 0 else sprev
        sa = tva_[u] + (F32(0.0) if has_[u] else prev)
        sb = tvb_[u] + (F32(0.0) if hbs_[u] else sa)
        if tla_[u]:
            t1[0] = sa
            sCf[wda_[u]] = t1u[0]
        if tlb_[u]:
            t1[0] = sb
            sCf[wdb_[u]] = t1u[0]
        if tlc_[u]:
            t1[0] = sc
            sCf[wdc_[u]] = t1u[0]
        cval = cute.arch.shuffle_sync(F32(0.0) if tlc_[u] else sc, 31)
    return cval


@cute.jit
def _scores_band(
    acc_S,
    rlb,
    sLB,
    slot0,
    stbase,
    scrb,
    tScS,
    lane,
    ntot,
    n0,
    b0,
    b1,
    wp,
    wb,
    lbase,
    NS: cutlass.Constexpr,
    NWIN: cutlass.Constexpr,
    STREAM: cutlass.Constexpr,
    GM: cutlass.Constexpr,
):
    t1 = cute.make_rmem_tensor((1,), F32)
    t1u = cute.recast_tensor(t1, Uint32)
    if ntot > 0:
        cute.arch.sync_warp()
        sCf = cute.make_tensor(
            cute.make_ptr(Uint32, stbase, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout(BM * BN),
        )
        wdd = (scrb - stbase) // 4
        cval = F32(0.0)
        step = 96 * NWIN
        nfull = ntot // step * step
        for w in cutlass.range(0, nfull, step, unroll=1):
            cp_ = cute.make_rmem_tensor((3 * NWIN,), Uint32)
            cb_ = cute.make_rmem_tensor((3 * NWIN,), F32)
            for u in cutlass.range_constexpr(3 * NWIN):
                cp_[u] = wp[u]
                cb_[u] = wb[u]
            if const_expr(GM):
                wbase = lbase + 8 * Int64(w)
                for u in cutlass.range_constexpr(NWIN):
                    for q in cutlass.range_constexpr(3):
                        p_, b_ = _win_load_gm(wbase, step + 96 * u + q)
                        wp[3 * u + q] = p_
                        wb[3 * u + q] = b_
            else:
                wb0 = b0 + 8 * Int64(w + step)
                wb1 = b1 + 8 * Int64(w + step)
                vl = w + step + 3 * lane
                for u in cutlass.range_constexpr(NWIN):
                    for q in cutlass.range_constexpr(3):
                        p_, b_ = _win_load(wb0, wb1, n0, vl, 96 * u + q)
                        wp[3 * u + q] = p_
                        wb[3 * u + q] = b_
            cval = _scan_windows3(
                sCf, t1, t1u, lane, w, ntot, n0, cval, cp_, cb_, wdd, NWIN, False, GM
            )
        if nfull < ntot:
            nwr = (ntot - nfull + 95) // 96
            for qn in cutlass.range_constexpr(1, NWIN + 1):
                if nwr == qn:
                    cval = _scan_windows3(
                        sCf, t1, t1u, lane, nfull, ntot, n0, cval, wp, wb, wdd, qn, True, GM
                    )
        cute.arch.sync_warp()
        if const_expr(STREAM):
            for e2 in cutlass.range_constexpr(NS // 2):
                e = 2 * e2
                r = tScS[e][0]
                col = tScS[e][1]
                s_ = e2 // (NS // 4)
                rf2 = cute.make_rmem_tensor((2,), F32)
                cute.autovec_copy(
                    cute.local_tile(sLB[r, None, slot0 + s_], (2,), ((col - CT * s_) // 2,)), rf2
                )
                acc_S[e] = acc_S[e] + (rf2[0] if rf2[0] > F32(0.0) else F32(0.0))
                acc_S[e + 1] = acc_S[e + 1] + (rf2[1] if rf2[1] > F32(0.0) else F32(0.0))
        else:
            rlbu = cute.recast_tensor(rlb, Uint32)
            for e2 in cutlass.range_constexpr(NS // 2):
                e = 2 * e2
                r = tScS[e][0]
                col = tScS[e][1]
                cute.autovec_copy(
                    cute.local_tile(sC[r, None], (2,), ((col ^ (r & 7) << 3) // 2,)),  # noqa: F821
                    cute.make_tensor(rlbu.iterator + e, cute.make_layout(2)),
                )
            for e in cutlass.range_constexpr(NS):
                acc_S[e] = acc_S[e] + (rlb[e] if rlb[e] > F32(0.0) else F32(0.0))


def _pv_issue(tiled_mma_pv, acc_O, rP, tOrVt, s):
    warpgroup.fence()
    atom_pv = cute.make_mma_atom(tiled_mma_pv.op)
    atom_pv.set(warpgroup.Field.ACCUMULATE, True)
    for kk in range(BN // 16):
        cute.gemm(atom_pv, acc_O, rP[None, None, kk], tOrVt[None, None, kk, s], acc_O)
    warpgroup.commit_group()


@cute.jit
def _direct_epilogue(
    acc_O,
    lsum,
    tScS,
    tOcO,
    rbase,
    N,
    li,
    pk,
    h,
    m_ref,
    mo,
    mob,
    mlse,
    NS: cutlass.Constexpr,
    NO: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    scl = cute.make_rmem_tensor((2,), F32)
    for rs in cutlass.range_constexpr(2):
        lt = lsum[rs]
        lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
        lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
        r = rbase + tScS[2 * rs][0]
        anyv = lt > 0.0
        scl[rs] = cute.arch.rcp_approx(lt) if anyv else F32(0.0)
        if tidx % 4 == 0:
            if r < N:
                mlse[li, pk, h, r] = (
                    m_ref + cute.math.log(_fmax(lt, F32(1e-30))) if anyv else F32(0.0)
                )
    obase = mo.iterator.toint()
    olh = Int64(li) * mo.stride[0] + Int64(pk) * mo.stride[1] + Int64(h) * mo.stride[3]
    obbase = mob.iterator.toint()
    olhb = Int64(li) * mob.stride[0] + Int64(pk) * mob.stride[1] + Int64(h) * mob.stride[3]
    for rs in cutlass.range_constexpr(2):
        r = rbase + tOcO[2 * rs][0]
        if r < N:
            orow = obase + 4 * (olh + Int64(r) * mo.stride[2])
            brow = obbase + 2 * (olhb + Int64(r) * mob.stride[2])
            for e4 in cutlass.range_constexpr(NO // 4):
                e = 4 * e4 + 2 * rs
                o2 = cute.make_rmem_tensor((2,), F32)
                o2[0] = acc_O[e] * scl[rs]
                o2[1] = acc_O[e + 1] * scl[rs]
                cute.autovec_copy(
                    o2,
                    cute.make_tensor(
                        cute.make_ptr(
                            F32,
                            orow + 4 * Int64(tOcO[e][1]),
                            cute.AddressSpace.gmem,
                            assumed_align=8,
                        ),
                        cute.make_layout((2,)),
                    ),
                )
                ob2 = cute.make_rmem_tensor((2,), BF16)
                ob2.store(o2.load().to(BF16))
                cute.autovec_copy(
                    ob2,
                    cute.make_tensor(
                        cute.make_ptr(
                            BF16,
                            brow + 2 * Int64(tOcO[e][1]),
                            cute.AddressSpace.gmem,
                            assumed_align=4,
                        ),
                        cute.make_layout((2,)),
                    ),
                )


PREP_V = 4


@cute.kernel
def _prep_kernel(
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mprm: cute.Tensor,
    mgrp: cute.Tensor,
    mrec: cute.Tensor,
    QB: cutlass.Constexpr,
    PT: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    NL = moff.shape[0]
    P = moff.shape[1]
    CAPT = mgrp.shape[1]
    qb = bx % QB
    zg = bx // QB
    g = zg % CAPT
    z = zg // CAPT
    if z < NL * P:
        li = z // P
        pk = z % P
        lo = Int32(moff[li, pk, g])
        hi = Int32(moff[li, pk, g + 1])
        ecap = Int32(mpair.shape[2])
        lo = lo if lo < ecap else ecap
        hi = hi if hi < ecap else ecap
        hi = hi if hi > lo else lo
        eoff = Int32(Int64(li) * mpair.stride[0] + Int64(pk) * mpair.stride[1] & 3)
        lo4 = lo - (eoff + lo & Int32(PREP_V - 1))
        ch = (hi - lo4 + QB - 1) // QB
        ch = ch + PREP_V - 1 & ~Int32(PREP_V - 1)
        a0 = lo4 + qb * ch
        a1 = a0 + ch
        a1 = a1 if a1 < hi else hi
        mref2 = F32((CAP_KNEE + CAP_W) * LOG2E)
        pbase = mpair.iterator.toint() + 4 * (
            Int64(li) * mpair.stride[0] + Int64(pk) * mpair.stride[1]
        )
        tbase = mt.iterator.toint() + 4 * (Int64(li) * mt.stride[0] + Int64(pk) * mt.stride[1])
        bbase = mb.iterator.toint() + 4 * (Int64(li) * mb.stride[0] + Int64(pk) * mb.stride[1])
        rbase = mrec.iterator.toint() + 4 * (
            Int64(li) * mrec.stride[0] + Int64(pk) * mrec.stride[1]
        )
        for e0 in cutlass.range(a0 + PREP_V * tidx, a1, PREP_V * PT, unroll=1):
            pv = cute.make_rmem_tensor((PREP_V,), Int32)
            tv = cute.make_rmem_tensor((PREP_V,), F32)
            bv = cute.make_rmem_tensor((PREP_V,), F32)
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(
                        Int32, pbase + 4 * Int64(e0), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    cute.make_layout((PREP_V,)),
                ),
                pv,
            )
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(
                        F32, tbase + 4 * Int64(e0), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    cute.make_layout((PREP_V,)),
                ),
                tv,
            )
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(
                        F32, bbase + 4 * Int64(e0), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    cute.make_layout((PREP_V,)),
                ),
                bv,
            )
            pp = Int32(-1)
            if e0 > lo:
                pp = mpair[li, pk, e0 - 1]
            pq = Int32(-1)
            if e0 + PREP_V < hi:
                pq = mpair[li, pk, e0 + PREP_V]
            recs = cute.make_rmem_tensor((2 * PREP_V,), F32)
            recsi = cute.recast_tensor(recs, Int32)
            for i in cutlass.range_constexpr(PREP_V):
                e = e0 + i
                pr = pv[i]
                prev = pp if i == 0 else pv[i - 1]
                nxt = pq if i == PREP_V - 1 else pv[i + 1]
                prev = prev if e > lo else Int32(-1)
                nxt = nxt if e + 1 < hi else Int32(-1)
                if e >= lo and e < hi:
                    gr = pr >> 9
                    gp = prev >> 9
                    if e == lo:
                        gp = Int32(-1)
                    if gr != gp:
                        for k in cutlass.range(gp + 1, gr + 1, unroll=1):
                            mgrp[z, g, k] = e
                rr = pr >> 5
                info = _lbword(rr, pr & 31)
                if prev != pr:
                    info = info | Int32(HEAD_BIT)
                if nxt != pr:
                    info = info | Int32(TAIL_BIT)
                tq = Int32(tv[i] * 65535.0 + 0.5)
                recsi[2 * i] = info | tq << 16
                recs[2 * i + 1] = bv[i] - mref2 + F32(tq) * (1.0 / 65535.0) * mref2
            if e0 >= lo and e0 + PREP_V <= hi:
                cute.autovec_copy(
                    recs,
                    cute.make_tensor(
                        cute.make_ptr(
                            F32, rbase + 8 * Int64(e0), cute.AddressSpace.gmem, assumed_align=16
                        ),
                        cute.make_layout((2 * PREP_V,)),
                    ),
                )
            else:
                for i in cutlass.range_constexpr(PREP_V):
                    if e0 + i >= lo and e0 + i < hi:
                        cute.autovec_copy(
                            cute.make_tensor(recs.iterator + 2 * i, cute.make_layout(2)),
                            cute.make_tensor(
                                cute.make_ptr(
                                    F32,
                                    rbase + 8 * Int64(e0 + i),
                                    cute.AddressSpace.gmem,
                                    assumed_align=8,
                                ),
                                cute.make_layout((2,)),
                            ),
                        )
        if qb == QB - 1:
            if tidx == 0:
                gl = Int32(-1)
                if hi > lo:
                    gl = mpair[li, pk, hi - 1] >> 9
                for k in cutlass.range(gl + 1, 9, unroll=1):
                    mgrp[z, g, k] = hi


@cute.kernel
def _prep_kernel_gm(
    mrp: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mgrp: cute.Tensor,
    mrec: cute.Tensor,
    nbx: I32,
    PT: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, z, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    P = moff.shape[1]
    li = z // P
    pk = z % P
    a = bx // nbx
    j = bx % nbx
    smem = cutlass.utils.SmemAllocator()
    sB = smem.allocate_tensor(Int32, cute.make_layout(32), 16)
    sS = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
    rp_lo = mrp[li, pk, a]
    rp_hi = mrp[li, pk, a + 1]
    g0 = rp_lo + 2 * j
    if g0 < rp_hi:
        has1 = g0 + 1 < rp_hi
        ecap = Int32(mpair.shape[2])
        lo = Int32(moff[li, pk, g0])
        mid = Int32(moff[li, pk, g0 + 1])
        hi = mid
        if has1:
            hi = Int32(moff[li, pk, g0 + 2])
        lo = lo if lo < ecap else ecap
        mid = mid if mid < ecap else ecap
        hi = hi if hi < ecap else ecap
        mid = mid if mid > lo else lo
        hi = hi if hi > mid else mid
        if tidx < 32:
            tt = tidx // 16
            k = tidx % 16
            st = lo if tt == 0 else mid
            en = mid if tt == 0 else hi
            sB[tidx] = st if k == 0 else en
        cute.arch.barrier()
        eoff = Int32(Int64(li) * mpair.stride[0] + Int64(pk) * mpair.stride[1] & 3)
        lo4 = lo - (eoff + lo & Int32(PREP_V - 1))
        mref2 = F32((CAP_KNEE + CAP_W) * LOG2E)
        pbase = mpair.iterator.toint() + 4 * (
            Int64(li) * mpair.stride[0] + Int64(pk) * mpair.stride[1]
        )
        tbase = mt.iterator.toint() + 4 * (Int64(li) * mt.stride[0] + Int64(pk) * mt.stride[1])
        bbase = mb.iterator.toint() + 4 * (Int64(li) * mb.stride[0] + Int64(pk) * mb.stride[1])
        rbase = mrec.iterator.toint() + 4 * (
            Int64(li) * mrec.stride[0] + Int64(pk) * mrec.stride[1]
        )
        for e0 in cutlass.range(lo4 + PREP_V * tidx, hi, PREP_V * PT, unroll=1):
            pv = cute.make_rmem_tensor((PREP_V,), Int32)
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(
                        Int32, pbase + 4 * Int64(e0), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    cute.make_layout((PREP_V,)),
                ),
                pv,
            )
            pp = Int32(-1)
            if e0 > lo:
                pp = mpair[li, pk, e0 - 1]
            for i in cutlass.range_constexpr(PREP_V):
                e = e0 + i
                if e >= lo and e < hi:
                    tt = Int32(1) if e >= mid else Int32(0)
                    st = mid if e >= mid else lo
                    prev = pp if i == 0 else pv[i - 1]
                    gr = pv[i] >> 9
                    gp = prev >> 9
                    if e == st:
                        gp = Int32(-1)
                    if gr != gp:
                        for k in cutlass.range(gp + 1, gr + 1, unroll=1):
                            sB[16 * tt + k] = e
        cute.arch.barrier()
        if tidx < 9:
            acc = lo
            for k2 in cutlass.range(tidx, unroll=1):
                acc = acc + (sB[k2 + 1] - sB[k2]) + (sB[16 + k2 + 1] - sB[16 + k2])
            sS[tidx] = acc
            mgrp[z, g0, tidx] = acc
        cute.arch.barrier()
        for e0 in cutlass.range(lo4 + PREP_V * tidx, hi, PREP_V * PT, unroll=1):
            pv = cute.make_rmem_tensor((PREP_V,), Int32)
            tv = cute.make_rmem_tensor((PREP_V,), F32)
            bv = cute.make_rmem_tensor((PREP_V,), F32)
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(
                        Int32, pbase + 4 * Int64(e0), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    cute.make_layout((PREP_V,)),
                ),
                pv,
            )
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(
                        F32, tbase + 4 * Int64(e0), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    cute.make_layout((PREP_V,)),
                ),
                tv,
            )
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(
                        F32, bbase + 4 * Int64(e0), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    cute.make_layout((PREP_V,)),
                ),
                bv,
            )
            pp = Int32(-1)
            if e0 > lo:
                pp = mpair[li, pk, e0 - 1]
            pq = Int32(-1)
            if e0 + PREP_V < hi:
                pq = mpair[li, pk, e0 + PREP_V]
            for i in cutlass.range_constexpr(PREP_V):
                e = e0 + i
                if e >= lo and e < hi:
                    pr = pv[i]
                    tt = Int32(1) if e >= mid else Int32(0)
                    st = mid if e >= mid else lo
                    en = hi if e >= mid else mid
                    prev = pp if i == 0 else pv[i - 1]
                    nxt = pq if i == PREP_V - 1 else pv[i + 1]
                    k = pr >> 9
                    n0k = sB[k + 1] - sB[k]
                    dest = sS[k] + (n0k if e >= mid else Int32(0)) + (e - sB[16 * tt + k])
                    rr = pr >> 5
                    info = _lbword(rr, pr & 31) + tt * (BM * CT)
                    if e == st or prev != pr:
                        info = info | Int32(HEAD_BIT)
                    if e + 1 == en or nxt != pr:
                        info = info | Int32(TAIL_BIT)
                    tq = Int32(tv[i] * 65535.0 + 0.5)
                    rec = cute.make_rmem_tensor((2,), F32)
                    reci = cute.recast_tensor(rec, Int32)
                    reci[0] = info | tq << 16
                    rec[1] = bv[i] - mref2 + F32(tq) * (1.0 / 65535.0) * mref2
                    cute.autovec_copy(
                        rec,
                        cute.make_tensor(
                            cute.make_ptr(
                                F32,
                                rbase + 8 * Int64(dest),
                                cute.AddressSpace.gmem,
                                assumed_align=8,
                            ),
                            cute.make_layout((2,)),
                        ),
                    )


@cute.kernel
def _attn_kernel(
    mq: cute.Tensor,
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    mrec: cute.Tensor,
    mgrp: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mob: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    mcnt: cute.Tensor,
    scale: F32,
    sl2: F32,
    capx: F32,
    tiled_mma_qk: cute.TiledMma,
    tiled_mma_pv: cute.TiledMma,
    sQ_layout: cute.ComposedLayout,
    sK_layout: cute.ComposedLayout,
    sBox_layout: cute.ComposedLayout,
    tma_k: cute.CopyAtom,
    tma_tk: cute.Tensor,
    tma_v: cute.CopyAtom,
    tma_tv: cute.Tensor,
    sLB_layout: cute.ComposedLayout,
    tma_lb: cute.CopyAtom,
    tma_tlb: cute.Tensor,
    tma_le: cute.CopyAtom,
    tma_tle: cute.Tensor,
    NSPL: cutlass.Constexpr,
    NWIN: cutlass.Constexpr,
    FQ: cutlass.Constexpr,
    HYB: cutlass.Constexpr,
    RAW_CAP: cutlass.Constexpr,
    GM: cutlass.Constexpr,
    DUMMY: cutlass.Constexpr,
    KS: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    h, bxs, z = cute.arch.block_idx()
    P = mq.shape[1]
    HD = mq.shape[2]  # noqa: F841
    N = mq.shape[3]
    bx = bxs // NSPL
    sp = bxs % NSPL
    if const_expr(HYB > 0):
        bx = bxs if bxs < HYB else HYB + (bxs - HYB) // NSPL
        sp = Int32(0) if bxs < HYB else (bxs - HYB) % NSPL
    if const_expr(FQ > 0 and HYB == 0):
        TRk = (N + BM - 1) // BM
        sp = bxs // TRk
        bx = bxs % TRk
    li = z // P
    pk = z % P
    rbase = bx * BM
    wg = cute.arch.make_warp_uniform(tidx // 128)
    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(BF16, sQ_layout.outer, 1024, sQ_layout.inner)
    sK = smem.allocate_tensor(BF16, sK_layout.outer, 1024, sK_layout.inner)
    sV = smem.allocate_tensor(BF16, sK_layout.outer, 1024, sK_layout.inner)
    sLB = smem.allocate_tensor(F32, sLB_layout.outer, 1024, sLB_layout.inner)
    sC = None
    sScr = smem.allocate_tensor(Uint32, cute.make_layout(SCR), 16)
    mbar = smem.allocate_array(Int64, 4 * KS)
    sflag = smem.allocate_tensor(Int32, cute.make_layout(1), 4)
    rp_lo = mrp[li, pk, bx]
    rp_hi = mrp[li, pk, bx + 1]
    nbt = (rp_hi - rp_lo + 1) // 2
    t_lo = sp * nbt // NSPL
    t_hi = (sp + 1) * nbt // NSPL
    if const_expr(HYB > 0):
        if bx < HYB:
            t_lo = Int32(0)
            t_hi = nbt
    if const_expr(FQ > 0):
        if const_expr(HYB == 0) or bx >= HYB:
            t_mid = (nbt * FQ + 32) // 64
            t_lo = Int32(0) if sp == 0 else t_mid
            t_hi = t_mid if sp == 0 else nbt
    short_envelope = t_hi - t_lo
    if tidx == 0:
        for i in cutlass.range_constexpr(KS):
            cute.arch.mbarrier_init(mbar + i, 1)
            cute.arch.mbarrier_init(mbar + KS + i, NT)
            cute.arch.mbarrier_init(mbar + 2 * KS + i, 1)
            cute.arch.mbarrier_init(mbar + 3 * KS + i, NT)
    if tidx < SCR:
        sScr[tidx] = Uint32(0)
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    if tidx < NT and short_envelope > 0:
        c8 = tidx % 16
        rq = tidx // 16
        qbase = mq.iterator.toint()
        qoff0 = Int64(li) * mq.stride[0] + Int64(pk) * mq.stride[1] + Int64(h) * mq.stride[2]
        sq3 = Int64(mq.stride[3])
        NQI = BM * DH // (8 * NT)
        for it in cutlass.range_constexpr(NQI):
            qi = rbase + rq + 16 * it
            qi = qi if qi < N else N - 1
            src = cute.make_tensor(
                cute.make_ptr(
                    BF16,
                    qbase + 2 * (qoff0 + Int64(qi) * sq3 + 8 * c8),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout((8,), stride=(1,)),
            )
            cute.autovec_copy(src, cute.local_tile(sQ[rq + 16 * it, None, 0], (8,), (c8,)))
        cute.arch.fence_proxy("async.shared", space="cta")
    if wg == NWG:
        cute.arch.warpgroup_reg_dealloc(PRODUCER_REGS)
        sKb = cute.make_tensor(
            cute.make_ptr(BF16, sK.iterator.toint(), cute.AddressSpace.smem, assumed_align=1024),
            sBox_layout,
        )
        sVb = cute.make_tensor(
            cute.make_ptr(BF16, sV.iterator.toint(), cute.AddressSpace.smem, assumed_align=1024),
            sBox_layout,
        )
        gK = cute.group_modes(cute.flat_divide(tma_tk, (CT, 64)), 0, 2)
        gV = cute.group_modes(cute.flat_divide(tma_tv, (CT, 64)), 0, 2)
        tKs, tKg = cpasync.tma_partition(
            tma_k, 0, cute.make_layout(1), cute.group_modes(sKb, 0, 2), gK
        )
        gLB = cute.group_modes(cute.flat_divide(tma_tlb, (BM, CT)), 0, 2)
        tLs, tLg = cpasync.tma_partition(
            tma_lb, 0, cute.make_layout(1), cute.group_modes(sLB, 0, 2), gLB
        )
        if const_expr(DUMMY):
            gLE = cute.group_modes(cute.flat_divide(tma_tle, (BM, CT)), 0, 2)
            tLes, tLeg = cpasync.tma_partition(
                tma_le, 0, cute.make_layout(1), cute.group_modes(sLB, 0, 2), gLE
            )
        tVs, tVg = cpasync.tma_partition(
            tma_v, 0, cute.make_layout(1), cute.group_modes(sVb, 0, 2), gV
        )
        ptid = tidx - NT
        if ptid == 0 and short_envelope > 0:
            cpasync.prefetch_descriptor(tma_k)
            cpasync.prefetch_descriptor(tma_v)
            cpasync.prefetch_descriptor(tma_lb)
            if const_expr(DUMMY):
                cpasync.prefetch_descriptor(tma_le)
            nb0 = short_envelope if short_envelope < KS else Int32(KS)
            for j in cutlass.range(nb0, unroll=1):
                g0 = rp_lo + 2 * (t_lo + j)
                c0 = mcols[li, pk, g0]
                c1 = c0
                has1 = g0 + 1 < rp_hi
                if has1:
                    c1 = mcols[li, pk, g0 + 1]
                if const_expr(DUMMY):
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + j, STAGE_BYTES + 2 * LB_BYTES)
                else:
                    nlt = Int32(2) if has1 else Int32(1)
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + j, STAGE_BYTES + nlt * LB_BYTES)
                for u in cutlass.range_constexpr(2):
                    cu = c0 if u == 0 else c1
                    for hf in cutlass.range_constexpr(2):
                        cute.copy(
                            tma_k,
                            tKg[None, cu, hf, h, z],
                            tKs[None, 4 * j + 2 * hf + u],
                            tma_bar_ptr=mbar + j,
                        )
                    if const_expr(u == 0):
                        gu = g0 if u == 0 else g0 + 1
                        cute.copy(
                            tma_lb,
                            tLg[None, 0, 0, z * mlb.shape[2] + gu],
                            tLs[None, 2 * j + u],
                            tma_bar_ptr=mbar + j,
                        )
                    elif has1:
                        cute.copy(
                            tma_lb,
                            tLg[None, 0, 0, z * mlb.shape[2] + g0 + 1],
                            tLs[None, 2 * j + 1],
                            tma_bar_ptr=mbar + j,
                        )
                    elif const_expr(DUMMY):
                        cute.copy(
                            tma_le, tLeg[None, 0, 0, 0], tLes[None, 2 * j + 1], tma_bar_ptr=mbar + j
                        )
                cute.arch.mbarrier_arrive_and_expect_tx(mbar + 2 * KS + j, STAGE_BYTES)
                for u in cutlass.range_constexpr(2):
                    cu = c0 if u == 0 else c1
                    for hf in cutlass.range_constexpr(2):
                        cute.copy(
                            tma_v,
                            tVg[None, cu, hf, h, z],
                            tVs[None, 4 * j + 2 * hf + u],
                            tma_bar_ptr=mbar + 2 * KS + j,
                        )
        cute.arch.griddepcontrol_wait()
        if ptid == 0 and short_envelope > KS:
            for j in cutlass.range(KS, short_envelope, 1, unroll=1):
                g0 = rp_lo + 2 * (t_lo + j)
                c0 = mcols[li, pk, g0]
                c1 = c0
                has1 = g0 + 1 < rp_hi
                if has1:
                    c1 = mcols[li, pk, g0 + 1]
                s = j % KS
                ph = j // KS % 2
                if j >= KS:
                    cute.arch.mbarrier_wait(mbar + KS + s, ph ^ 1)
                if const_expr(DUMMY):
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + s, STAGE_BYTES + 2 * LB_BYTES)
                else:
                    nlt = Int32(2) if has1 else Int32(1)
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + s, STAGE_BYTES + nlt * LB_BYTES)
                for u in cutlass.range_constexpr(2):
                    cu = c0 if u == 0 else c1
                    for hf in cutlass.range_constexpr(2):
                        cute.copy(
                            tma_k,
                            tKg[None, cu, hf, h, z],
                            tKs[None, 4 * s + 2 * hf + u],
                            tma_bar_ptr=mbar + s,
                        )
                    if const_expr(u == 0):
                        gu = g0 if u == 0 else g0 + 1
                        cute.copy(
                            tma_lb,
                            tLg[None, 0, 0, z * mlb.shape[2] + gu],
                            tLs[None, 2 * s + u],
                            tma_bar_ptr=mbar + s,
                        )
                    elif has1:
                        cute.copy(
                            tma_lb,
                            tLg[None, 0, 0, z * mlb.shape[2] + g0 + 1],
                            tLs[None, 2 * s + 1],
                            tma_bar_ptr=mbar + s,
                        )
                    elif const_expr(DUMMY):
                        cute.copy(
                            tma_le, tLeg[None, 0, 0, 0], tLes[None, 2 * s + 1], tma_bar_ptr=mbar + s
                        )
                if j >= KS:
                    cute.arch.mbarrier_wait(mbar + 3 * KS + s, ph ^ 1)
                cute.arch.mbarrier_arrive_and_expect_tx(mbar + 2 * KS + s, STAGE_BYTES)
                for u in cutlass.range_constexpr(2):
                    cu = c0 if u == 0 else c1
                    for hf in cutlass.range_constexpr(2):
                        cute.copy(
                            tma_v,
                            tVg[None, cu, hf, h, z],
                            tVs[None, 4 * s + 2 * hf + u],
                            tma_bar_ptr=mbar + 2 * KS + s,
                        )
    else:
        cute.arch.warpgroup_reg_alloc(CONSUMER_REGS)
        cute.arch.barrier(barrier_id=1, number_of_threads=NT)
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        thr_mma_pv = tiled_mma_pv.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(wg * 128)
        wg_mma_pv = tiled_mma_pv.get_slice(wg * 128)
        tScS = thr_mma_qk.partition_C(cute.make_identity_tensor((BM, BN)))
        tOcO = thr_mma_pv.partition_C(cute.make_identity_tensor((BM, DH)))
        acc_S = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((BM, BN)), F32)
        acc_O = cute.make_rmem_tensor(tiled_mma_pv.partition_shape_C((BM, DH)), F32)
        frgA_layout = _acc_to_frgA(acc_S.layout)
        rP = cute.make_rmem_tensor(frgA_layout, BF16)
        NS = cute.size(acc_S)
        NO = cute.size(acc_O)
        m_ref = F32(CAP_KNEE + CAP_W)
        mref2 = F32((CAP_KNEE + CAP_W) * LOG2E)
        lane = tidx % 32
        kgrp = tidx // 32
        recbase = mrec.iterator.toint() + 4 * (
            Int64(li) * mrec.stride[0] + Int64(pk) * mrec.stride[1]
        )
        lbsm = sLB.iterator.toint()
        scrsm = sScr.iterator.toint()
        rlb = cute.make_rmem_tensor((NS,), F32)
        acc_O.fill(0.0)
        lsum = cute.make_rmem_tensor((2,), F32)
        lsum.fill(0.0)
        tSrQ = tiled_mma_qk.make_fragment_A(wg_mma_qk.partition_A(sQ))
        tSrK = tiled_mma_qk.make_fragment_B(wg_mma_qk.partition_B(sK))
        tOrVt = tiled_mma_pv.make_fragment_B(wg_mma_pv.partition_B(_transpose_view(sV)))
        cute.arch.griddepcontrol_wait()
        el0 = Int32(0)
        eh0 = Int32(0)
        el1 = Int32(0)
        eh1 = Int32(0)
        if short_envelope > 0:
            gq = rp_lo + 2 * t_lo
            el0 = mgrp[z, gq, kgrp]
            eh0 = mgrp[z, gq, kgrp + 1]
            if const_expr(not GM):
                if gq + 1 < rp_hi:
                    el1 = mgrp[z, gq + 1, kgrp]
                    eh1 = mgrp[z, gq + 1, kgrp + 1]
        for b in cutlass.range(short_envelope, unroll=1):
            s = b % KS
            ph = b // KS % 2
            sp_ = (b + KS - 1) % KS
            pph = (b - 1) // KS % 2
            g0 = rp_lo + 2 * (t_lo + b)
            n0 = eh0 - el0
            ntot = n0 + (eh1 - el1)
            wp = cute.make_rmem_tensor((3 * NWIN,), Uint32)
            wb = cute.make_rmem_tensor((3 * NWIN,), F32)
            lbase = recbase + 8 * Int64(el0 + 3 * lane)
            b0 = lbase
            b1 = lbase
            if const_expr(GM):
                for u in cutlass.range_constexpr(NWIN):
                    for q in cutlass.range_constexpr(3):
                        p_, b_ = _win_load_gm(lbase, 96 * u + q)
                        wp[3 * u + q] = p_
                        wb[3 * u + q] = b_
            else:
                b0 = recbase + 8 * Int64(el0 + 3 * lane)
                b1 = recbase + 8 * Int64(el1 - n0 + 3 * lane)
                vl0 = 3 * lane
                for u in cutlass.range_constexpr(NWIN):
                    for q in cutlass.range_constexpr(3):
                        p_, b_ = _win_load(b0, b1, n0, vl0, 96 * u + q)
                        wp[3 * u + q] = p_
                        wb[3 * u + q] = b_
            nl0 = Int32(0)
            nh0 = Int32(0)
            nl1 = Int32(0)
            nh1 = Int32(0)
            if b + 1 < short_envelope:
                gq = g0 + 2
                nl0 = mgrp[z, gq, kgrp]
                nh0 = mgrp[z, gq, kgrp + 1]
                if const_expr(not GM):
                    if gq + 1 < rp_hi:
                        nl1 = mgrp[z, gq + 1, kgrp]
                        nh1 = mgrp[z, gq + 1, kgrp + 1]
            cute.arch.mbarrier_wait(mbar + s, ph)
            warpgroup.fence()
            atom_qk = cute.make_mma_atom(tiled_mma_qk.op)
            atom_qk.set(warpgroup.Field.ACCUMULATE, False)
            for kk in cutlass.range_constexpr(DH // 16):
                cute.gemm(atom_qk, acc_S, tSrQ[None, None, kk, 0], tSrK[None, None, kk, s], acc_S)
                atom_qk.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.commit_group()
            if b > 0:
                cute.arch.mbarrier_wait(mbar + 2 * KS + sp_, pph)
                _pv_issue(tiled_mma_pv, acc_O, rP, tOrVt, sp_)
                warpgroup.wait_group(1)
            else:
                warpgroup.wait_group(0)
            if const_expr(not RAW_CAP):
                _lb_lds(rlb, sLB, 2 * s, g0 + 1 < rp_hi, tScS, NS, DUMMY)
            _scores_core(
                acc_S,
                rlb,
                sLB,
                2 * s,
                g0 + 1 < rp_hi,
                sC,
                tScS,
                scale,
                sl2,
                capx,
                mref2,
                ntot,
                NS,
                RAW_CAP,
                DUMMY,
            )
            if const_expr(not V_RELEASE_LATE):
                if b > 0:
                    warpgroup.wait_group(0)
                    cute.arch.mbarrier_arrive(mbar + 3 * KS + sp_)
            _scores_band(
                acc_S,
                rlb,
                sLB,
                2 * s,
                lbsm + 4 * BM * BN * s,
                scrsm,
                tScS,
                lane,
                ntot,
                n0,
                b0,
                b1,
                wp,
                wb,
                lbase,
                NS,
                NWIN,
                RAW_CAP,
                GM,
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(mbar + KS + s)
            el0 = nl0
            eh0 = nh0
            el1 = nl1
            eh1 = nh1
            lr = cute.make_rmem_tensor((4,), F32)
            for rs in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(4):
                    e = 2 * rs + 4 * j
                    lr[j] = acc_S[e] + acc_S[e + 1] + (acc_S[e + 16] + acc_S[e + 17])
                lr[0] = lr[0] + lr[1]
                lr[2] = lr[2] + lr[3]
                lsum[rs] = lsum[rs] + (lr[0] + lr[2])
            if b > 0:
                warpgroup.wait_group(0)
                if const_expr(V_RELEASE_LATE):
                    cute.arch.mbarrier_arrive(mbar + 3 * KS + sp_)
            if b + 1 < short_envelope:
                cute.arch.sync_warp()
            for i in cutlass.range_constexpr(NS // 2):
                pv2 = cute.make_tensor(acc_S.iterator + 2 * i, cute.make_layout(2)).load()
                cute.make_tensor(rP.iterator + 2 * i, cute.make_layout(2)).store(pv2.to(BF16))
        if short_envelope > 0:
            sl = (short_envelope + KS - 1) % KS
            pl_ = (short_envelope - 1) // KS % 2
            cute.arch.mbarrier_wait(mbar + 2 * KS + sl, pl_)
            _pv_issue(tiled_mma_pv, acc_O, rP, tOrVt, sl)
            if const_expr(NSPL > 1):
                cute.arch.griddepcontrol_launch_dependents()
        warpgroup.wait_group(0)
        if const_expr(NSPL > 1):
            split_row = True
            if const_expr(HYB > 0):
                split_row = bx >= HYB
            for rs in cutlass.range_constexpr(2):
                lt = lsum[rs]
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
                r = rbase + tScS[2 * rs][0]
                if tidx % 4 == 0:
                    if r < N:
                        if split_row:
                            mpl[z, h, sp, r] = lt
            pobase = mpo.iterator.toint()
            pzh = Int64(z) * mpo.stride[0] + Int64(h) * mpo.stride[1] + Int64(sp) * mpo.stride[3]
            for rs in cutlass.range_constexpr(2):
                r = rbase + tOcO[2 * rs][0]
                if r < N:
                    if split_row:
                        prow = pobase + 4 * (pzh + Int64(r) * mpo.stride[2])
                        for e4 in cutlass.range_constexpr(NO // 4):
                            e = 4 * e4 + 2 * rs
                            cute.autovec_copy(
                                cute.make_tensor(acc_O.iterator + e, cute.make_layout(2)),
                                cute.make_tensor(
                                    cute.make_ptr(
                                        F32,
                                        prow + 4 * Int64(tOcO[e][1]),
                                        cute.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    cute.make_layout((2,)),
                                ),
                            )
            cnt_ptr = mcnt.iterator + (
                Int64(z) * mcnt.stride[0] + Int64(h) * mcnt.stride[1] + Int64(bx) * mcnt.stride[2]
            )
            if const_expr(FINALIZE_IN_KERNEL):
                cute.arch.fence_acq_rel_gpu()
                cute.arch.barrier(barrier_id=1, number_of_threads=NT)
                if tidx == 0:
                    old = cute.arch.atomic_add(cnt_ptr, Int32(1), sem="acq_rel", scope="gpu")
                    expected = Int32(NSPL)
                    if const_expr(HYB > 0):
                        expected = Int32(1) if bx < HYB else Int32(NSPL)
                    sflag[0] = Int32(1) if old == expected - 1 else Int32(0)
                cute.arch.barrier(barrier_id=1, number_of_threads=NT)
            else:
                sflag[0] = Int32(0)
            if const_expr(FINALIZE_IN_KERNEL) and sflag[0] == 1:
                cute.arch.fence_acq_rel_gpu()
                fr = rbase + tidx // 2
                fh = tidx % 2
                if fr < N:
                    lt = F32(0.0)
                    for s_ in cutlass.range_constexpr(NSPL):
                        lt = lt + mpl[z, h, s_, fr]
                    anyv = lt > 0.0
                    inv = cute.arch.rcp_approx(lt) if anyv else F32(0.0)
                    prow0 = pobase + 4 * (
                        Int64(z) * mpo.stride[0]
                        + Int64(h) * mpo.stride[1]
                        + Int64(fr) * mpo.stride[2]
                        + Int64(64 * fh)
                    )
                    pss = 4 * Int64(mpo.stride[3])
                    orow = mo.iterator.toint() + 4 * (
                        Int64(li) * mo.stride[0]
                        + Int64(pk) * mo.stride[1]
                        + Int64(fr) * mo.stride[2]
                        + Int64(h) * mo.stride[3]
                        + Int64(64 * fh)
                    )
                    brow = mob.iterator.toint() + 2 * (
                        Int64(li) * mob.stride[0]
                        + Int64(pk) * mob.stride[1]
                        + Int64(fr) * mob.stride[2]
                        + Int64(h) * mob.stride[3]
                        + Int64(64 * fh)
                    )
                    for g4 in cutlass.range_constexpr(4):
                        fl = cute.make_rmem_tensor((NSPL * 16,), F32)
                        for s_ in cutlass.range_constexpr(NSPL):
                            for c4 in cutlass.range_constexpr(4):
                                cute.autovec_copy(
                                    cute.make_tensor(
                                        cute.make_ptr(
                                            F32,
                                            prow0 + pss * s_ + 64 * g4 + 16 * c4,
                                            cute.AddressSpace.gmem,
                                            assumed_align=16,
                                        ),
                                        cute.make_layout((4,)),
                                    ),
                                    cute.make_tensor(
                                        fl.iterator + 16 * s_ + 4 * c4, cute.make_layout(4)
                                    ),
                                )
                        for c4 in cutlass.range_constexpr(4):
                            acc4 = cute.make_rmem_tensor((4,), F32)
                            for c in cutlass.range_constexpr(4):
                                acc4[c] = fl[4 * c4 + c]
                            for s_ in cutlass.range_constexpr(1, NSPL):
                                for c in cutlass.range_constexpr(4):
                                    acc4[c] = acc4[c] + fl[16 * s_ + 4 * c4 + c]
                            for c in cutlass.range_constexpr(4):
                                acc4[c] = acc4[c] * inv
                            cute.autovec_copy(
                                acc4,
                                cute.make_tensor(
                                    cute.make_ptr(
                                        F32,
                                        orow + 64 * g4 + 16 * c4,
                                        cute.AddressSpace.gmem,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout((4,)),
                                ),
                            )
                            ob4 = cute.make_rmem_tensor((4,), BF16)
                            ob4.store(acc4.load().to(BF16))
                            cute.autovec_copy(
                                ob4,
                                cute.make_tensor(
                                    cute.make_ptr(
                                        BF16,
                                        brow + 32 * g4 + 8 * c4,
                                        cute.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    cute.make_layout((4,)),
                                ),
                            )
                    if fh == 0:
                        mlse[li, pk, h, fr] = (
                            m_ref + cute.math.log(_fmax(lt, F32(1e-30))) if anyv else F32(0.0)
                        )
                cute.arch.barrier(barrier_id=1, number_of_threads=NT)
                if tidx == 0:
                    cute.arch.atomic_exch(cnt_ptr, Int32(0), scope="gpu")
            if const_expr(HYB > 0):
                if bx < HYB:
                    _direct_epilogue(
                        acc_O, lsum, tScS, tOcO, rbase, N, li, pk, h, m_ref, mo, mob, mlse, NS, NO
                    )
        else:
            scl = cute.make_rmem_tensor((2,), F32)
            for rs in cutlass.range_constexpr(2):
                lt = lsum[rs]
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 1)
                lt = lt + cute.arch.shuffle_sync_bfly(lt, 2)
                r = rbase + tScS[2 * rs][0]
                anyv = lt > 0.0
                scl[rs] = cute.arch.rcp_approx(lt) if anyv else F32(0.0)
                if tidx % 4 == 0:
                    if r < N:
                        mlse[li, pk, h, r] = (
                            m_ref + cute.math.log(_fmax(lt, F32(1e-30))) if anyv else F32(0.0)
                        )
            obase = mo.iterator.toint()
            olh = Int64(li) * mo.stride[0] + Int64(pk) * mo.stride[1] + Int64(h) * mo.stride[3]
            obbase = mob.iterator.toint()
            olhb = Int64(li) * mob.stride[0] + Int64(pk) * mob.stride[1] + Int64(h) * mob.stride[3]
            for rs in cutlass.range_constexpr(2):
                r = rbase + tOcO[2 * rs][0]
                if r < N:
                    orow = obase + 4 * (olh + Int64(r) * mo.stride[2])
                    brow = obbase + 2 * (olhb + Int64(r) * mob.stride[2])
                    for e4 in cutlass.range_constexpr(NO // 4):
                        e = 4 * e4 + 2 * rs
                        o2 = cute.make_rmem_tensor((2,), F32)
                        o2[0] = acc_O[e] * scl[rs]
                        o2[1] = acc_O[e + 1] * scl[rs]
                        cute.autovec_copy(
                            o2,
                            cute.make_tensor(
                                cute.make_ptr(
                                    F32,
                                    orow + 4 * Int64(tOcO[e][1]),
                                    cute.AddressSpace.gmem,
                                    assumed_align=8,
                                ),
                                cute.make_layout((2,)),
                            ),
                        )
                        ob2 = cute.make_rmem_tensor((2,), BF16)
                        ob2.store(o2.load().to(BF16))
                        cute.autovec_copy(
                            ob2,
                            cute.make_tensor(
                                cute.make_ptr(
                                    BF16,
                                    brow + 2 * Int64(tOcO[e][1]),
                                    cute.AddressSpace.gmem,
                                    assumed_align=4,
                                ),
                                cute.make_layout((2,)),
                            ),
                        )
        if const_expr(INVAL_AT_EXIT == 2):
            cute.arch.barrier(barrier_id=1, number_of_threads=NT)
            if tidx == 0:
                for i in cutlass.range_constexpr(4 * KS):
                    prims.mbarrier_inval(mbar + i)
    if const_expr(INVAL_AT_EXIT == 1):
        cute.arch.barrier()


@cute.kernel
def _combine_kernel(
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mob: cute.Tensor,
    mlse: cute.Tensor,
    NSPL: cutlass.Constexpr,
    HYB: cutlass.Constexpr,
    RPW: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, h, z = cute.arch.block_idx()
    P = mo.shape[1]
    N = mo.shape[2]
    li = z // P
    pk = z % P
    r0 = HYB * BM + (bx * 16 + tidx // 32) * RPW
    d4 = tidx % 32
    cute.arch.griddepcontrol_wait()
    m_ref = F32(CAP_KNEE + CAP_W)
    pobase = mpo.iterator.toint()
    fr = cute.make_rmem_tensor((RPW * NSPL * 4,), F32)
    ls = cute.make_rmem_tensor((RPW * NSPL,), F32)
    for i in cutlass.range_constexpr(RPW):
        r = r0 + i
        rc = r if r < N else N - 1
        for s in cutlass.range_constexpr(NSPL):
            ls[i * NSPL + s] = mpl[z, h, s, rc]
            off = (
                Int64(z) * mpo.stride[0]
                + Int64(h) * mpo.stride[1]
                + Int64(rc) * mpo.stride[2]
                + Int64(s) * mpo.stride[3]
                + Int64(4 * d4)
            )
            cute.autovec_copy(
                cute.make_tensor(
                    cute.make_ptr(F32, pobase + 4 * off, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((4,)),
                ),
                cute.make_tensor(fr.iterator + 4 * (i * NSPL + s), cute.make_layout(4)),
            )
    for i in cutlass.range_constexpr(RPW):
        r = r0 + i
        if r < N:
            lt = F32(0.0)
            acc = cute.make_rmem_tensor((4,), F32)
            acc.fill(0.0)
            for s in cutlass.range_constexpr(NSPL):
                lt = lt + ls[i * NSPL + s]
                for c in cutlass.range_constexpr(4):
                    acc[c] = acc[c] + fr[4 * (i * NSPL + s) + c]
            anyv = lt > 0.0
            inv = cute.arch.rcp_approx(lt) if anyv else F32(0.0)
            o4 = cute.make_rmem_tensor((4,), F32)
            for c in cutlass.range_constexpr(4):
                o4[c] = acc[c] * inv
            ooff = (
                Int64(li) * mo.stride[0]
                + Int64(pk) * mo.stride[1]
                + Int64(r) * mo.stride[2]
                + Int64(h) * mo.stride[3]
                + Int64(4 * d4)
            )
            cute.autovec_copy(
                o4,
                cute.make_tensor(
                    cute.make_ptr(
                        F32,
                        mo.iterator.toint() + 4 * ooff,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((4,)),
                ),
            )
            ob4 = cute.make_rmem_tensor((4,), BF16)
            ob4.store(o4.load().to(BF16))
            boff = (
                Int64(li) * mob.stride[0]
                + Int64(pk) * mob.stride[1]
                + Int64(r) * mob.stride[2]
                + Int64(h) * mob.stride[3]
                + Int64(4 * d4)
            )
            cute.autovec_copy(
                ob4,
                cute.make_tensor(
                    cute.make_ptr(
                        BF16,
                        mob.iterator.toint() + 2 * boff,
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    ),
                    cute.make_layout((4,)),
                ),
            )
            if d4 == 0:
                mlse[li, pk, h, r] = (
                    m_ref + cute.math.log(_fmax(lt, F32(1e-30))) if anyv else F32(0.0)
                )


@cute.jit
def _host(
    mq: cute.Tensor,
    mk: cute.Tensor,
    mv: cute.Tensor,
    mrp: cute.Tensor,
    mcols: cute.Tensor,
    mlb: cute.Tensor,
    moff: cute.Tensor,
    mpair: cute.Tensor,
    mt: cute.Tensor,
    mb: cute.Tensor,
    mgrp: cute.Tensor,
    mprm: cute.Tensor,
    mo: cute.Tensor,
    mob: cute.Tensor,
    mlse: cute.Tensor,
    mpo: cute.Tensor,
    mpl: cute.Tensor,
    mrec: cute.Tensor,
    mcnt: cute.Tensor,
    mle: cute.Tensor,
    scale: F32,
    sl2: F32,
    capx: F32,
    NGB: I32,
    stream: cuda.CUstream,
    QB: cutlass.Constexpr,
    PT: cutlass.Constexpr,
    NSPL: cutlass.Constexpr,
    NWIN: cutlass.Constexpr,
    FQ: cutlass.Constexpr,
    HYB: cutlass.Constexpr,
    RAW_CAP: cutlass.Constexpr,
    RPW: cutlass.Constexpr,
    GM: cutlass.Constexpr,
    DUMMY: cutlass.Constexpr,
    KS: cutlass.Constexpr,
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
        (64, DH),
        a_source=warpgroup.OperandSource.RMEM,
    )
    sQ_layout = _smem_layout(BM, DH, 1)
    sK_layout = _smem_layout(BN, DH, KS)
    box_atom = warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, BF16, 64), BF16
    )
    box_layout = cute.tile_to_shape(box_atom, (CT, 64), (0, 1))
    sBox_layout = cute.tile_to_shape(box_atom, (CT, 64, 4 * KS), (0, 1, 2))
    NL = mq.shape[0]
    P = mq.shape[1]
    HD = mq.shape[2]
    N = mq.shape[3]
    Z = NL * P
    mk4 = cute.make_tensor(
        mk.iterator,
        cute.make_layout((N, DH, HD, Z), stride=(mk.stride[3], 1, mk.stride[2], mk.stride[1])),
    )
    mv4 = cute.make_tensor(
        mv.iterator,
        cute.make_layout((N, DH, HD, Z), stride=(mv.stride[3], 1, mv.stride[2], mv.stride[1])),
    )
    tma_k, tma_tk = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mk4, box_layout, (CT, 64)
    )
    tma_v, tma_tv = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mv4, box_layout, (CT, 64)
    )
    lb_atom = warpgroup.make_smem_layout_atom(
        sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, F32, CT), F32
    )
    lb_outer = cute.make_layout(((4, 2, BM // 8), CT), stride=((2 * CT, CT, 8 * CT), 1))
    lb_box = cute.make_composed_layout(lb_atom.inner, 0, lb_outer)
    sLB_layout = cute.make_composed_layout(
        lb_atom.inner,
        0,
        cute.make_layout(((4, 2, BM // 8), CT, 2 * KS), stride=((2 * CT, CT, 8 * CT), 1, BM * CT)),
    )
    rs_ = mlb.stride[3]
    mlb4 = cute.make_tensor(
        mlb.iterator,
        cute.make_layout(
            ((4, 2, BM // 8), CT, mlb.shape[2] * Z),
            stride=((rs_, 4 * rs_, 8 * rs_), 1, mlb.stride[2]),
        ),
    )
    tma_lb, tma_tlb = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mlb4, lb_box, (BM, CT)
    )
    mle4 = cute.make_tensor(
        mle.iterator,
        cute.make_layout(((4, 2, BM // 8), CT, 1), stride=((CT, 4 * CT, 8 * CT), 1, BM * CT)),
    )
    tma_le, tma_tle = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mle4, lb_box, (BM, CT)
    )
    TR = (N + BM - 1) // BM
    if const_expr(GM):
        NBX = ((N + CT - 1) // CT + 1) // 2
        _prep_kernel_gm(mrp, moff, mpair, mt, mb, mgrp, mrec, NBX, PT).launch(
            grid=(TR * NBX, Z, 1), block=(PT, 1, 1), stream=stream
        )
    else:
        _prep_kernel(moff, mpair, mt, mb, mprm, mgrp, mrec, QB, PT).launch(
            grid=(NGB, 1, 1), block=(PT, 1, 1), stream=stream
        )
    _attn_kernel(
        mq,
        mrp,
        mcols,
        mlb,
        mrec,
        mgrp,
        mprm,
        mo,
        mob,
        mlse,
        mpo,
        mpl,
        mcnt,
        scale,
        sl2,
        capx,
        tiled_mma_qk,
        tiled_mma_pv,
        sQ_layout,
        sK_layout,
        sBox_layout,
        tma_k,
        tma_tk,
        tma_v,
        tma_tv,
        sLB_layout,
        tma_lb,
        tma_tlb,
        tma_le,
        tma_tle,
        NSPL,
        NWIN,
        FQ,
        HYB,
        RAW_CAP,
        GM,
        DUMMY,
        KS,
    ).launch(
        grid=(HD, HYB + (TR - HYB) * NSPL if HYB > 0 else TR * NSPL, Z),
        block=(NTH, 1, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=True,
    )
    if const_expr(NSPL > 1 and (not FINALIZE_IN_KERNEL)):
        _combine_kernel(mpo, mpl, mprm, mo, mob, mlse, NSPL, HYB, RPW).launch(
            grid=((N - HYB * BM + 16 * RPW - 1) // (16 * RPW), HD, Z),
            block=(512, 1, 1),
            stream=stream,
            use_pdl=True,
        )


_COMPILED = {}


def _ct(t, ld):
    return from_dlpack(t.detach(), assumed_align=16).mark_layout_dynamic(leading_dim=ld)


def _nspl(ctas, sms, maxb):
    return min(
        range(1, max(1, min(16, maxb)) + 1),
        key=lambda n: (ctas * n + sms - 1) // sms / n * (1.0 + 0.05 * n),
    )


def setup(context):
    ax = context["axes"]
    dev = torch.device(context["device"])
    NL, P, N, HD, CAPT, CAPE = (int(ax[k]) for k in ("NL", "P", "N", "HD", "CAPT", "CAPE"))
    TR = (N + BM - 1) // BM
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(idx).multi_processor_count
    nspl = _nspl(TR * HD * NL * P, sms, ((N + CT - 1) // CT + 1) // 2)
    Z = NL * P
    units = TR * HD * Z
    fq = 0
    hyb = 0
    row_blocks = ((N + CT - 1) // CT + 1) // 2
    if row_blocks >= 4:
        if 2 * units > sms and 64 * units <= sms * FQ_UNEVEN:
            fq = FQ_UNEVEN_LONG if row_blocks > 16 else FQ_UNEVEN
            nspl = 2
        elif 2 * sms < units and 4 * units <= 9 * sms:
            fq = FQ_UNEVEN3
            nspl = 2
    if N == 2048 and HD == 12 and (Z == 1):
        fq = 0
        hyb = 10
        nspl = 2
    if N == 3072 and HD == 12 and (Z == 1) and (sms == 132):
        fq = 0
        hyb = 22
        nspl = 5
    cape = (N + CT - 1) // CT  # noqa: F841
    nwin = NWIN_DENSE
    rpw = max(1, min(8, -(-(N * HD * Z * 32) // (2048 * sms))))
    if N == 1024 and HD == 12 and (Z == 1):
        rpw = 3
    st = {
        "sms": sms,
        "rpw": rpw,
        "nspl": nspl,
        "fq": fq,
        "hyb": hyb,
        "nwin": nwin,
        "grp": torch.zeros((Z, CAPT, GRP_W), dtype=torch.int32, device=dev),
        "lbe": torch.full((BM, CT), EMPTY, dtype=torch.float32, device=dev),
        "rec": torch.zeros((NL, P, (CAPE + REC_PAD) * 2), dtype=torch.float32, device=dev),
        "po": torch.zeros(
            (Z, HD, N, nspl, DH) if nspl > 1 else (1, 1, 1, 1, DH), dtype=torch.float32, device=dev
        ),
        "pl": torch.zeros(
            (Z, HD, nspl, N) if nspl > 1 else (1, 1, 1, 4), dtype=torch.float32, device=dev
        ),
        "cnt": torch.zeros((Z, HD, TR), dtype=torch.int32, device=dev),
    }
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
    o32,
    o,
    lse,
):
    if int(periodic) != 1:
        raise NotImplementedError("periodic dense forward only (periodic = 1)")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise TypeError("q / k / v must be bfloat16")
    if o32.dtype != torch.float32 or o.dtype != torch.bfloat16 or lse.dtype != torch.float32:
        raise TypeError("o32 / lse must be float32 and o bfloat16")
    NL, P, HD, N, dh = (int(x) for x in q.shape)
    if dh != DH or q.stride(4) != 1 or k.stride(4) != 1 or (v.stride(4) != 1):
        raise ValueError("head_dim 128 with unit inner stride expected")
    if o32.stride(4) != 1 or o.stride(4) != 1 or lse.stride(3) != 1:
        raise ValueError("unit inner stride expected on the outputs")
    if not pt_lb.is_contiguous():
        raise ValueError("contiguous pt_lb (NL, P, CAPT, 128, 32) expected")
    CAPT = int(pt_cols.shape[2])
    CAPE = int(pt_pair.shape[2])
    Z = NL * P
    nspl = state["nspl"]
    nwin = state["nwin"]
    prep_chunk = 1024 if CAPE > 2048 * CAPT else 2048
    QB = max(1, min(8, -(-CAPE // (CAPT * prep_chunk))))
    PT = 288 if N == 2048 else PREP_T_SPARSE if QB == 1 and CAPT > 1024 else PREP_T
    NGB = Z * CAPT * QB
    TRn = (N + BM - 1) // BM
    nbx = ((N + CT - 1) // CT + 1) // 2
    G = TRn * nbx * Z
    gm = G >= 1024 and (HD >= 8 or G >= 2048)
    if gm:
        QB = 1
        PT = 1024
        while PT > 128 and PT * G > state["sms"] * 2048:
            PT //= 2
        NGB = G
    args = (
        _ct(q, 4),
        _ct(k, 4),
        _ct(v, 4),
        _ct(pt_rowptr, 2),
        _ct(pt_cols, 2),
        _ct(pt_lb, 4),
        _ct(pt_off, 2),
        _ct(pt_pair, 2),
        _ct(pt_t, 2),
        _ct(pt_b, 2),
        _ct(state["grp"], 2),
        _ct(params, 2),
        _ct(o32, 4),
        _ct(o, 4),
        _ct(lse, 3),
        _ct(state["po"], 4),
        _ct(state["pl"], 3),
        _ct(state["rec"], 2),
        _ct(state["cnt"], 2),
        _ct(state["lbe"], 1),
    )
    sc = float(scale)
    scal = (F32(sc), F32(sc * LOG2E), F32(CAP_KNEE / sc), I32(NGB))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fq = state["fq"]
    hyb = state["hyb"]
    rawcap = True
    rpw = state["rpw"]
    dummy = HD == 4
    ks = KST_LONG if N == 3072 and HD >= 8 else KST
    key = (QB, PT, nspl, nwin, fq, hyb, rawcap, rpw, gm, dummy, ks)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(
            _host, *args, *scal, stream, QB, PT, nspl, nwin, fq, hyb, rawcap, rpw, gm, dummy, ks
        )
        _COMPILED[key] = fn
    fn(*args, *scal, stream)
