# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import make_ptr

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
GM = cute.AddressSpace.gmem

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
TMAX = 256
NTHR = 128
PREP_THR = 256
TILES_THR = 256
TILES_CTAS = 432
ROWLST = 512


def _split3(x):
    h = x.to(BF16)
    r1 = x - h.to(F32)
    m = r1.to(BF16)
    r2 = r1 - m.to(F32)
    lo = r2.to(BF16)
    return h, m, lo


@cute.kernel
def _prep_tiles_kernel(
    pq: cute.Pointer,
    pk: cute.Pointer,
    pv: cute.Pointer,
    po: cute.Pointer,
    pdo: cute.Pointer,
    plse: cute.Pointer,
    wq: cute.Pointer,
    wk: cute.Pointer,
    wv: cute.Pointer,
    wdo: cute.Pointer,
    wD: cute.Pointer,
    wL: cute.Pointer,
    pcnt: cute.Pointer,
    poff: cute.Pointer,
    ppair: cute.Pointer,
    plb: cute.Pointer,
    wPW: cute.Pointer,
    wCM: cute.Pointer,
    pcols: cute.Pointer,
    wNC: cute.Pointer,
    wCMap: cute.Pointer,
    prp: cute.Pointer,
    TC: I32,
    N: I32,
    NP: I32,
    HD: I32,
    P: I32,
    LP: I32,
    CAPT: I32,
    CAPE: I32,
    qsl: I64,
    qsp: I64,
    qsh: I64,
    qsr: I64,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    osl: I64,
    osp: I64,
    osr: I64,
    lsl: I64,
    lsp: I64,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nr = NP // 16
    _ = nr * HD * LP
    ntile = CAPT * LP
    if bid >= ntile:
        pb_ = bid - ntile
        rb = pb_ % nr
        z = pb_ // nr
        h = z % HD
        lp = z // HD
        if tid < 2 * NTHR:
            tg = tid // NTHR
            td = tid - tg * NTHR
            li = lp // P
            p = lp - li * P
            qb = I64(li) * qsl + I64(p) * qsp + I64(h) * qsh
            kb = I64(li) * ksl + I64(p) * ksp + I64(h) * ksh
            vb = I64(li) * vsl + I64(p) * vsp + I64(h) * vsh
            ob = I64(li) * osl + I64(p) * osp + I64(h) * 128
            lb = I64(li) * lsl + I64(p) * lsp + I64(h) * I64(N)
            wbase = (I64(lp) * I64(HD) + I64(h)) * I64(3) * I64(NP)
            npl = I64(NP) * 128
            xs = cute.make_rmem_tensor((4, 8), F32)
            for r in cutlass.range_constexpr(8):
                n = rb * 16 + tg * 8 + r
                xq = F32(0.0)
                xk = F32(0.0)
                xv = F32(0.0)
                xd = F32(0.0)
                if n < N:
                    xq = pq[qb + I64(n) * qsr + I64(td)]
                    xk = pk[kb + I64(n) * ksr + I64(td)]
                    xv = pv[vb + I64(n) * vsr + I64(td)]
                    xd = pdo[ob + I64(n) * osr + I64(td)]
                xs[0, r] = xq
                xs[1, r] = xk
                xs[2, r] = xv
                xs[3, r] = xd
            for r in cutlass.range_constexpr(8):
                n = rb * 16 + tg * 8 + r
                off = (wbase + I64(n)) * 128 + I64(td)
                a0, a1, a2 = _split3(xs[0, r])
                wq[off] = a0
                wq[off + npl] = a1
                wq[off + 2 * npl] = a2
                b0, b1, b2 = _split3(xs[1, r])
                wk[off] = b0
                wk[off + npl] = b1
                wk[off + 2 * npl] = b2
                c0, c1, c2 = _split3(xs[2, r])
                wv[off] = c0
                wv[off + npl] = c1
                wv[off + 2 * npl] = c2
                d0, d1, d2 = _split3(xs[3, r])
                wdo[off] = d0
                wdo[off + npl] = d1
                wdo[off + 2 * npl] = d2
            wi = tid // 32
            lane = tid - wi * 32
            for rr in cutlass.range_constexpr(2):
                n = rb * 16 + wi * 2 + rr
                ds = F32(0.0)
                lv = F32(0.0)
                if n < N:
                    rowo = ob + I64(n) * osr
                    for u in cutlass.range_constexpr(4):
                        dd = I64(lane * 4 + u)
                        ds = ds + po[rowo + dd] * pdo[rowo + dd]
                    lv = plse[lb + I64(n)] * LOG2E
                ds = cute.arch.warp_reduction_sum(ds)
                if lane == 0:
                    roff = (I64(lp) * I64(HD) + I64(h)) * I64(NP) + I64(n)
                    wD[roff] = ds
                    wL[roff] = lv

    smem = utils.SmemAllocator()
    sS = smem.allocate_tensor(I32, cute.make_layout(4096), byte_alignment=16)
    sE = smem.allocate_tensor(I32, cute.make_layout(4096), byte_alignment=16)
    sF = smem.allocate_tensor(I32, cute.make_layout(8), byte_alignment=16)
    if bid < ntile:
        t = bid % CAPT
        lp = bid // CAPT
        nnz = pcnt[I64(lp) * 3]
        if t < nnz:
            for q in cutlass.range(tid, 4096, 2 * NTHR):
                sS[q] = I32(0)
                sE[q] = I32(0)
            cute.arch.sync_threads()
            ob = I64(lp) * (I64(CAPT) + 1)
            e0 = I32(poff[ob + I64(t)])
            e1 = I32(poff[ob + I64(t) + 1])
            eb = I64(lp) * I64(CAPE)
            gP = cute.make_rmem_tensor((3, 4), I32)
            for eb4 in cutlass.range(e0, e1, 4 * 2 * NTHR):
                for u in cutlass.range_constexpr(4):
                    e = eb4 + tid + u * 2 * NTHR
                    pr = I32(0)
                    prv = I32(-1)
                    nxt = I32(-1)
                    if e < e1:
                        pr = ppair[eb + I64(e)]
                        if e > e0:
                            prv = ppair[eb + I64(e - 1)]
                        if e < e1 - 1:
                            nxt = ppair[eb + I64(e + 1)]
                    gP[0, u] = pr
                    gP[1, u] = prv
                    gP[2, u] = nxt
                for u in cutlass.range_constexpr(4):
                    e = eb4 + tid + u * 2 * NTHR
                    if e < e1:
                        pr = gP[0, u]
                        if gP[1, u] != pr:
                            sS[pr] = e - e0
                        if gP[2, u] != pr:
                            sE[pr] = e - e0 + 1
            cute.arch.sync_threads()
            base = (I64(lp) * I64(CAPT) + I64(t)) * 4096
            mask = I32(0)
            for q0 in cutlass.range(0, 4096, 4 * 2 * NTHR):
                lvs = cute.make_rmem_tensor((4,), F32)
                for u in cutlass.range_constexpr(4):
                    lvs[u] = plb[base + I64(q0 + tid + u * 2 * NTHR)]
                for u in cutlass.range_constexpr(4):
                    q = q0 + tid + u * 2 * NTHR
                    st = sS[q]
                    cn = sE[q] - st
                    wPW[base + I64(q)] = st | (cn << 20)
                    if lvs[u] > -5.0e29:
                        mask = mask | (I32(1) << (q >> 9))
                    if cn > 0:
                        mask = mask | (I32(1) << (q >> 9))
            mask = cute.arch.warp_redux_sync(mask, "or")
            if (tid & 31) == 0:
                sF[tid >> 5] = mask
            cute.arch.sync_threads()
            m = I32(0)
            for cc in cutlass.range_constexpr(8):
                m = m | sF[cc]
            if m != 0:
                bcol = pcols[I64(lp) * I64(CAPT) + I64(t)]
                if tid == 0:
                    cute.arch.atomic_add(wNC + (I64(lp) * I64(TC) + I64(bcol)), cute.arch.popc(m))
                ntr = (N + 127) // 128
                rb0 = I64(lp) * I64(ntr + 1)
                for a in cutlass.range(tid, ntr, 2 * NTHR):
                    if prp[rb0 + I64(a)] <= t:
                        if prp[rb0 + I64(a) + 1] > t:
                            wCMap[(I64(lp) * I64(TC) + I64(bcol)) * I64(ntr) + I64(a)] = (t + 1) | (
                                m << 24
                            )
            if tid == 0:
                wCM[I64(lp) * I64(CAPT) + I64(t)] = m


@cute.jit
def _prep_tiles_host(
    pq: cute.Pointer,
    pk: cute.Pointer,
    pv: cute.Pointer,
    po: cute.Pointer,
    pdo: cute.Pointer,
    plse: cute.Pointer,
    wq: cute.Pointer,
    wk: cute.Pointer,
    wv: cute.Pointer,
    wdo: cute.Pointer,
    wD: cute.Pointer,
    wL: cute.Pointer,
    pcnt: cute.Pointer,
    poff: cute.Pointer,
    ppair: cute.Pointer,
    plb: cute.Pointer,
    wPW: cute.Pointer,
    wCM: cute.Pointer,
    pcols: cute.Pointer,
    wNC: cute.Pointer,
    wCMap: cute.Pointer,
    prp: cute.Pointer,
    TC: I32,
    N: I32,
    NP: I32,
    HD: I32,
    P: I32,
    LP: I32,
    CAPT: I32,
    CAPE: I32,
    qsl: I64,
    qsp: I64,
    qsh: I64,
    qsr: I64,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    osl: I64,
    osp: I64,
    osr: I64,
    lsl: I64,
    lsp: I64,
    stream: cuda.CUstream,
):
    grid = (NP // 16) * HD * LP + CAPT * LP
    _prep_tiles_kernel(
        pq,
        pk,
        pv,
        po,
        pdo,
        plse,
        wq,
        wk,
        wv,
        wdo,
        wD,
        wL,
        pcnt,
        poff,
        ppair,
        plb,
        wPW,
        wCM,
        pcols,
        wNC,
        wCMap,
        prp,
        TC,
        N,
        NP,
        HD,
        P,
        LP,
        CAPT,
        CAPE,
        qsl,
        qsp,
        qsh,
        qsr,
        ksl,
        ksp,
        ksh,
        ksr,
        vsl,
        vsp,
        vsh,
        vsr,
        osl,
        osp,
        osr,
        lsl,
        lsp,
    ).launch(grid=[grid, 1, 1], block=[2 * NTHR, 1, 1], stream=stream)


def _sw_layout(rows, cols):
    if cols == 128 or cols == 64:
        atom = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
        )
    elif cols == 32:
        atom = cute.make_composed_layout(
            cute.make_swizzle(2, 3, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
        )
    else:
        atom = cute.make_composed_layout(
            cute.make_swizzle(1, 3, 3), 0, cute.make_layout((8, 16), stride=(16, 1))
        )
    return cute.tile_to_shape(atom, (rows, cols), (0, 1))


def _gemm6(tmma, acc, A, B, k):
    cute.gemm(tmma, acc, A[2][None, None, k], B[0][None, None, k], acc)
    cute.gemm(tmma, acc, A[1][None, None, k], B[1][None, None, k], acc)
    cute.gemm(tmma, acc, A[0][None, None, k], B[2][None, None, k], acc)
    cute.gemm(tmma, acc, A[1][None, None, k], B[0][None, None, k], acc)
    cute.gemm(tmma, acc, A[0][None, None, k], B[1][None, None, k], acc)
    cute.gemm(tmma, acc, A[0][None, None, k], B[0][None, None, k], acc)


@cute.jit
def _row_issue(R, buf, t, bcol):
    tl = I64(R.lp) * I64(R.CAPT) + I64(t)
    xb = ((I64(R.lp) * I64(R.CAPT) + I64(t)) * I64(R.HD) + I64(R.h)) * 3 * 4096
    for pl in cutlass.range_constexpr(3):
        offx = cute.assume(xb + I64(pl) * 4096 + I64(R.rh) * 64, divby=8)
        gX = cute.make_tensor(R.wdx + offx, cute.make_layout((32, R.RH), stride=(128, 1)))
        cute.copy(R.g2s, R.thr_g.partition_S(gX), R.thr_g.partition_D(R.sXj[buf][pl]))
        offk = cute.assume(
            (R.kplane0 + I64(pl) * I64(R.NP) + I64(bcol) * 32) * 128 + I64(R.half) * R.DW, divby=8
        )
        gKr = cute.make_tensor(R.wk + offk, cute.make_layout((32, R.DW), stride=(128, 1)))
        cute.copy(R.g2s_k, R.thr_gk.partition_S(gKr), R.thr_gk.partition_D(R.sKr[buf][pl]))
    cute.arch.cp_async_commit_group()
    return R.wCM[tl]


@cute.jit
def _row_compute(R, buf, msk):
    sAc = [R.cpA.partition_S(R.sXt[buf][i]) for i in range(3)]
    sBc = [R.cpB.partition_S(R.sKt[buf][i]) for i in range(3)]
    b0 = (msk >> (R.rh * 4 + R.wm)) & 1
    b1 = b0
    if cutlass.const_expr(R.RH == 128):
        b1 = (msk >> (R.wm + 4)) & 1
    d0 = b0 == 0
    d1 = b1 == 0
    if (b0 | b1) != 0:
        for kk in cutlass.range_constexpr(2):
            for pl in cutlass.range_constexpr(3):
                cute.copy(R.tcpA, sAc[pl][None, None, kk], R.rAc[pl][None, None, kk])
                cute.copy(R.tcpB, sBc[pl][None, None, kk], R.rBc[pl][None, None, kk])
                if d0:
                    R.rA[pl][None, 0, kk].fill(0.0)
                if cutlass.const_expr(R.RH == 128):
                    if d1:
                        R.rA[pl][None, 1, kk].fill(0.0)
            _gemm6(R.tmma_r, R.acc, R.rA, R.rB, kk)


class _RowCtx:
    pass


@cute.jit
def _row_role(
    wdx: cute.Pointer,
    wk: cute.Pointer,
    prp: cute.Pointer,
    pcols: cute.Pointer,
    wCM: cute.Pointer,
    pdq: cute.Pointer,
    N: I32,
    NP: I32,
    T: I32,
    HD: I32,
    P: I32,
    CAPT: I32,
    scale: F32,
    qsl: I64,
    qsp: I64,
    qsh: I64,
    qsr: I64,
    tmma_r: cute.TiledMma,
    RH: cutlass.Constexpr[int],
    NQ: cutlass.Constexpr[int],
    tid: I32,
    ar: I32,
    hh: I32,
    lp: I32,
    VEC: cutlass.Constexpr[int] = 0,
    NW: cutlass.Constexpr[int] = 4,
):
    NT = NW * 32
    DW = 128 // NQ
    a = ar
    rh = I32(0)
    if cutlass.const_expr(RH == 64):
        a = ar // 2
        rh = ar - a * 2
    h = hh // NQ
    half = hh - h * NQ
    li = lp // P
    p = lp - li * P

    smem = utils.SmemAllocator()
    lay_x = _sw_layout(32, RH)
    lay_k = _sw_layout(32, DW)
    R = _RowCtx()
    R.DW = DW
    R.sXj = [
        [smem.allocate_tensor(BF16, lay_x, byte_alignment=128) for _ in range(3)] for _ in range(2)
    ]
    R.sKr = [
        [smem.allocate_tensor(BF16, lay_k, byte_alignment=128) for _ in range(3)] for _ in range(2)
    ]
    R.sXt = [
        [
            cute.composition(R.sXj[bb][i], cute.make_layout((RH, 32), stride=(32, 1)))
            for i in range(3)
        ]
        for bb in range(2)
    ]
    R.sKt = [
        [
            cute.composition(R.sKr[bb][i], cute.make_layout((DW, 32), stride=(32, 1)))
            for i in range(3)
        ]
        for bb in range(2)
    ]
    sL = smem.allocate_tensor(I32, cute.make_layout(ROWLST + 16), byte_alignment=16)

    cp_atom = cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), BF16, num_bits_per_copy=128
    )
    R.g2s = cute.make_tiled_copy_tv(
        cp_atom, cute.make_layout((NT // 8, 8), stride=(8, 1)), cute.make_layout((1, 8))
    )
    R.thr_g = R.g2s.get_slice(tid)
    if cutlass.const_expr(DW >= 64):
        R.g2s_k = R.g2s
    else:
        R.g2s_k = cute.make_tiled_copy_tv(
            cp_atom, cute.make_layout((32, 4), stride=(4, 1)), cute.make_layout((1, 8))
        )
    R.thr_gk = R.g2s_k.get_slice(tid)
    R.tmma_r = tmma_r
    thr_r = tmma_r.get_slice(tid)
    ldAt = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16)
    ldBt = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BF16)
    R.tcpA = cute.make_tiled_copy_A(ldAt, tmma_r)
    R.tcpB = cute.make_tiled_copy_B(ldBt, tmma_r)
    R.cpA = R.tcpA.get_slice(tid)
    R.cpB = R.tcpB.get_slice(tid)
    R.rA = [thr_r.make_fragment_A(thr_r.partition_A(R.sXt[0][i])) for i in range(3)]
    R.rB = [thr_r.make_fragment_B(thr_r.partition_B(R.sKt[0][i])) for i in range(3)]
    R.rAc = [R.cpA.retile(R.rA[i]) for i in range(3)]
    R.rBc = [R.cpB.retile(R.rB[i]) for i in range(3)]
    R.acc = cute.make_rmem_tensor(thr_r.partition_shape_C((RH, DW)), F32)
    R.acc.fill(0.0)
    tc = thr_r.partition_C(cute.make_identity_tensor((RH, DW)))
    R.pcols, R.lp, R.CAPT, R.HD, R.h, R.wdx, R.wk, R.NP, R.half = (
        pcols,
        lp,
        CAPT,
        HD,
        h,
        wdx,
        wk,
        NP,
        half,
    )
    R.rh = rh
    R.RH = RH
    R.wCM = wCM
    R.wm = (tid // 32) % 4
    R.kplane0 = (I64(lp) * I64(HD) + I64(h)) * 3 * I64(NP)

    T1 = T + 1
    r0 = prp[I64(lp) * I64(T1) + I64(a)]
    r1 = prp[I64(lp) * I64(T1) + I64(a) + 1]
    nt0 = r1 - r0
    pm = 0xFF
    sh = I32(0)
    if cutlass.const_expr(RH == 64):
        pm = 0xF
        sh = rh * 4
    tl0 = I64(lp) * I64(CAPT) + I64(r0)
    nt = I32(0)
    if nt0 <= NT:
        wi = tid // 32
        lane = tid - wi * 32
        j = wi * 32 + lane
        f = I32(0)
        if j < nt0:
            f = ((wCM[tl0 + I64(j)] & 0xFF) >> sh) & pm
        bal = cute.arch.vote_ballot_sync(f != 0)
        pre = cute.arch.popc(bal & ((I32(1) << lane) - 1))
        if lane == 0:
            sL[ROWLST + wi] = cute.arch.popc(bal)
        cute.arch.sync_threads()
        base = I32(0)
        for w in cutlass.range_constexpr(NW):
            if wi > w:
                base = base + sL[ROWLST + w]
        if f != 0:
            sL[base + pre] = j | (pcols[tl0 + I64(j)] << 10) | ((f << sh) << 24)
        if tid == 0:
            tot = I32(0)
            for w in cutlass.range_constexpr(NW):
                tot = tot + sL[ROWLST + w]
            sL[ROWLST + 8] = tot
        cute.arch.sync_threads()
        nt = sL[ROWLST + 8]
    else:
        for j in cutlass.range(tid, nt0, NT):
            sL[j] = ((wCM[tl0 + I64(j)] & 0xFF) >> sh) & pm
        cute.arch.sync_threads()
        if tid < 32:
            cnt = I32(0)
            for j0 in cutlass.range(0, nt0, 32):
                j = j0 + tid
                f = I32(0)
                if j < nt0:
                    f = sL[j]
                bal = cute.arch.vote_ballot_sync(f != 0)
                pre = cute.arch.popc(bal & ((I32(1) << tid) - 1))
                if f != 0:
                    sL[cnt + pre] = j | (pcols[tl0 + I64(j)] << 10) | ((f << sh) << 24)
                cnt = cnt + cute.arch.popc(bal)
            if tid == 0:
                sL[ROWLST] = cnt
        cute.arch.sync_threads()
        nt = sL[ROWLST]
    m0 = I32(0)
    m1 = I32(0)
    if nt > 0:
        e0 = sL[0]
        _row_issue(R, 0, r0 + (e0 & 0x3FF), (e0 >> 10) & 0x3FF)
        m0 = (e0 >> 24) & 0xFF
    for n2 in cutlass.range((nt + 1) // 2):
        n = n2 * 2
        if n + 1 < nt:
            e1 = sL[n + 1]
            _row_issue(R, 1, r0 + (e1 & 0x3FF), (e1 >> 10) & 0x3FF)
            m1 = (e1 >> 24) & 0xFF
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        _row_compute(R, 0, m0)
        cute.arch.sync_threads()
        if n + 1 < nt:
            if n + 2 < nt:
                e2 = sL[n + 2]
                _row_issue(R, 0, r0 + (e2 & 0x3FF), (e2 >> 10) & 0x3FF)
                m0 = (e2 >> 24) & 0xFF
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            _row_compute(R, 1, m1)
            cute.arch.sync_threads()

    qb = I64(li) * qsl + I64(p) * qsp + I64(h) * qsh
    if cutlass.const_expr(VEC):
        for e2 in cutlass.range_constexpr(cute.size(R.acc) // 2):
            crd = tc[2 * e2]
            row = a * 128 + rh * 64 + crd[0]
            if row < N:
                v2 = cute.make_rmem_tensor((2,), F32)
                v2[0] = R.acc[2 * e2] * scale
                v2[1] = R.acc[2 * e2 + 1] * scale
                oq = cute.assume(qb + I64(row) * qsr + I64(half * DW + crd[1]), divby=2)
                cute.autovec_copy(v2, cute.make_tensor(pdq + oq, cute.make_layout(2)))
    else:
        for e in cutlass.range_constexpr(cute.size(R.acc)):
            crd = tc[e]
            i = crd[0]
            d = crd[1]
            row = a * 128 + rh * 64 + i
            if row < N:
                pdq[qb + I64(row) * qsr + I64(half * DW + d)] = R.acc[e] * scale


@cute.jit
def _fin_role(
    wdlb: cute.Pointer,
    wdet: cute.Pointer,
    wdeb: cute.Pointer,
    pcnt: cute.Pointer,
    plb: cute.Pointer,
    odlb: cute.Pointer,
    odet: cute.Pointer,
    odeb: cute.Pointer,
    wpK: cute.Pointer,
    wpV: cute.Pointer,
    wMeta: cute.Pointer,
    pdk: cute.Pointer,
    pdv: cute.Pointer,
    HD: I32,
    LP: I32,
    CAPT: I32,
    CAPE: I32,
    N: I32,
    TC: I32,
    P: I32,
    scale: F32,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    g: I64,
    lp: I32,
    tmma_s: cute.TiledMma,
):
    nkv = I64(HD) * I64(TC) * 1024
    if g < nkv:
        hu = g // (I64(TC) * 1024)
        rem = g - hu * (I64(TC) * 1024)
        bcol = rem // 1024
        jd = (rem - bcol * 1024) * 4
        col = bcol * 32 + jd // 128
        d = jd - (jd // 128) * 128
        meta = wMeta[(I64(lp) * I64(HD) + hu) * I64(TC) + bcol]
        nparts = (meta >> 12) & 0xFFF
        if meta == 0 or nparts > 1:
            sk = cute.make_rmem_tensor((4,), F32)
            sv = cute.make_rmem_tensor((4,), F32)
            sk.fill(0.0)
            sv.fill(0.0)
            if meta != 0:
                i0 = I64((meta & 0xFFF) - 1)
                for kp in cutlass.range(nparts):
                    sl = I64(0)
                    if kp == 0:
                        sl = I64((meta >> 24) & 1)
                    pb = ((i0 + I64(kp)) * 2 + sl) * 4096 + jd
                    for u in cutlass.range_constexpr(4):
                        sk[u] = sk[u] + wpK[pb + u]
                        sv[u] = sv[u] + wpV[pb + u]
            if col < I64(N):
                li = lp // P
                p = lp - li * P
                kb = I64(li) * ksl + I64(p) * ksp + hu * ksh + col * ksr + d
                vb = I64(li) * vsl + I64(p) * vsp + hu * vsh + col * vsr + d
                for u in cutlass.range_constexpr(4):
                    pdk[kb + u] = sk[u] * scale
                    pdv[vb + u] = sv[u]
    hstride = I64(LP) * I64(CAPT) * 4096
    if g < I64(CAPT) * 1024:
        glb = I64(lp) * I64(CAPT) * 4096 + g * 4
        t = (g * 4) // 4096
        kq = I32(g - t * 1024)
        cq = kq >> 7
        tcs = tmma_s.get_slice(kq & 127).partition_C(cute.make_identity_tensor((32, 16)))
        tb = I64(lp) * I64(CAPT) * 4096 + t * 4096
        qo = cute.make_rmem_tensor((4,), I32)
        for u in cutlass.range_constexpr(4):
            crd = tcs[u]
            qo[u] = (cq * 16 + crd[1]) * 32 + crd[0]
        nnz = pcnt[I64(lp) * 3]
        s4 = cute.make_rmem_tensor((4,), F32)
        s4.fill(0.0)
        if t < I64(nnz):
            cmk = plb[I64(lp) * I64(CAPT) + t]
            if ((cmk >> cq) & 1) != 0:
                wq4 = [cute.make_rmem_tensor((4,), F32) for _ in range(4)]
                for h0 in cutlass.range(0, HD, 4):
                    for hh in cutlass.range_constexpr(4):
                        if h0 + hh < HD:
                            cute.autovec_copy(
                                cute.make_tensor(
                                    wdlb + cute.assume(I64(h0 + hh) * hstride + glb, divby=4),
                                    cute.make_layout(4),
                                ),
                                wq4[hh],
                            )
                    for hh in cutlass.range_constexpr(4):
                        if h0 + hh < HD:
                            for u in cutlass.range_constexpr(4):
                                s4[u] = s4[u] + wq4[hh][u]
        for u in cutlass.range_constexpr(4):
            odlb[tb + I64(qo[u])] = s4[u]
    if g * 4 < I64(CAPE):
        live_ent = I64(pcnt[I64(lp) * 3 + 1])
        cape4 = ((I64(CAPE) + 3) // 4) * 4
        hs = I64(LP) * cape4 * 2
        e0 = g * 4
        st4 = cute.make_rmem_tensor((4,), F32)
        sb4 = cute.make_rmem_tensor((4,), F32)
        st4.fill(0.0)
        sb4.fill(0.0)
        if e0 + 3 < live_ent:
            wb = (I64(lp) * cape4 + e0) * 2
            qa = [cute.make_rmem_tensor((4,), F32) for _ in range(4)]
            qb = [cute.make_rmem_tensor((4,), F32) for _ in range(4)]
            for h0 in cutlass.range(0, HD, 4):
                for hh in cutlass.range_constexpr(4):
                    if h0 + hh < HD:
                        o0 = cute.assume(I64(h0 + hh) * hs + wb, divby=8)
                        cute.autovec_copy(cute.make_tensor(wdet + o0, cute.make_layout(4)), qa[hh])
                        cute.autovec_copy(
                            cute.make_tensor(wdet + o0 + 4, cute.make_layout(4)), qb[hh]
                        )
                for hh in cutlass.range_constexpr(4):
                    if h0 + hh < HD:
                        st4[0] = st4[0] + qa[hh][0]
                        sb4[0] = sb4[0] + qa[hh][1]
                        st4[1] = st4[1] + qa[hh][2]
                        sb4[1] = sb4[1] + qa[hh][3]
                        st4[2] = st4[2] + qb[hh][0]
                        sb4[2] = sb4[2] + qb[hh][1]
                        st4[3] = st4[3] + qb[hh][2]
                        sb4[3] = sb4[3] + qb[hh][3]
        else:
            if e0 < live_ent:
                for h in cutlass.range(HD):
                    for u in cutlass.range_constexpr(4):
                        e = e0 + u
                        if e < live_ent:
                            o0 = I64(h) * hs + (I64(lp) * cape4 + e) * 2
                            st4[u] = st4[u] + wdet[o0]
                            sb4[u] = sb4[u] + wdet[o0 + 1]
        ob = I64(lp) * I64(CAPE) + e0
        if (CAPE & 3) == 0:
            cute.autovec_copy(
                st4, cute.make_tensor(odet + cute.assume(ob, divby=4), cute.make_layout(4))
            )
            cute.autovec_copy(
                sb4, cute.make_tensor(odeb + cute.assume(ob, divby=4), cute.make_layout(4))
            )
        else:
            for u in cutlass.range_constexpr(4):
                if e0 + u < I64(CAPE):
                    odet[ob + u] = st4[u]
                    odeb[ob + u] = sb4[u]


@cute.kernel
def _fin_kernel(
    wdlb: cute.Pointer,
    wdet: cute.Pointer,
    wdeb: cute.Pointer,
    pcnt: cute.Pointer,
    plb: cute.Pointer,
    odlb: cute.Pointer,
    odet: cute.Pointer,
    odeb: cute.Pointer,
    wpK: cute.Pointer,
    wpV: cute.Pointer,
    wMeta: cute.Pointer,
    pdk: cute.Pointer,
    pdv: cute.Pointer,
    HD: I32,
    LP: I32,
    CAPT: I32,
    CAPE: I32,
    N: I32,
    TC: I32,
    P: I32,
    scale: F32,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    tmma_s: cute.TiledMma,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, lp, _ = cute.arch.block_idx()
    g = I64(bid) * 256 + I64(tid)
    _fin_role(
        wdlb,
        wdet,
        wdeb,
        pcnt,
        plb,
        odlb,
        odet,
        odeb,
        wpK,
        wpV,
        wMeta,
        pdk,
        pdv,
        HD,
        LP,
        CAPT,
        CAPE,
        N,
        TC,
        P,
        scale,
        ksl,
        ksp,
        ksh,
        ksr,
        vsl,
        vsp,
        vsh,
        vsr,
        g,
        lp,
        tmma_s,
    )


@cute.jit
def _fin_host(
    wdlb: cute.Pointer,
    wdet: cute.Pointer,
    wdeb: cute.Pointer,
    pcnt: cute.Pointer,
    plb: cute.Pointer,
    odlb: cute.Pointer,
    odet: cute.Pointer,
    odeb: cute.Pointer,
    wpK: cute.Pointer,
    wpV: cute.Pointer,
    wMeta: cute.Pointer,
    pdk: cute.Pointer,
    pdv: cute.Pointer,
    HD: I32,
    LP: I32,
    CAPT: I32,
    CAPE: I32,
    N: I32,
    TC: I32,
    P: I32,
    scale: F32,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    NFB: I32,
    stream: cuda.CUstream,
):
    tmma_s = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BF16, F32, (16, 8, 16)), (2, 2, 1), permutation_mnk=(32, 16, 16)
    )
    _fin_kernel(
        wdlb,
        wdet,
        wdeb,
        pcnt,
        plb,
        odlb,
        odet,
        odeb,
        wpK,
        wpV,
        wMeta,
        pdk,
        pdv,
        HD,
        LP,
        CAPT,
        CAPE,
        N,
        TC,
        P,
        scale,
        ksl,
        ksp,
        ksh,
        ksr,
        vsl,
        vsp,
        vsh,
        vsr,
        tmma_s,
    ).launch(grid=[NFB, LP, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _rowfin_kernel(
    wdx: cute.Pointer,
    wk: cute.Pointer,
    prp: cute.Pointer,
    pcols: cute.Pointer,
    wCM: cute.Pointer,
    pdq: cute.Pointer,
    N: I32,
    NP: I32,
    T: I32,
    HD: I32,
    P: I32,
    CAPT: I32,
    scale: F32,
    qsl: I64,
    qsp: I64,
    qsh: I64,
    qsr: I64,
    wdlb: cute.Pointer,
    wdet: cute.Pointer,
    wdeb: cute.Pointer,
    pcnt: cute.Pointer,
    plb: cute.Pointer,
    odlb: cute.Pointer,
    odet: cute.Pointer,
    odeb: cute.Pointer,
    wpK: cute.Pointer,
    wpV: cute.Pointer,
    wMeta: cute.Pointer,
    pdk: cute.Pointer,
    pdv: cute.Pointer,
    LP: I32,
    CAPE: I32,
    TC: I32,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    NROW: I32,
    NFB: I32,
    tmma_r: cute.TiledMma,
    tmma_s: cute.TiledMma,
    RH: cutlass.Constexpr[int],
    NQ: cutlass.Constexpr[int],
    VEC: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    if bid < NROW:
        nar = T * (128 // RH)
        ar = bid % nar
        rest = bid // nar
        hh = rest % (HD * NQ)
        lpr = rest // (HD * NQ)
        _row_role(
            wdx,
            wk,
            prp,
            pcols,
            wCM,
            pdq,
            N,
            NP,
            T,
            HD,
            P,
            CAPT,
            scale,
            qsl,
            qsp,
            qsh,
            qsr,
            tmma_r,
            RH,
            NQ,
            tid,
            ar,
            hh,
            lpr,
            VEC,
        )
    else:
        fb = bid - NROW
        lpf = fb // NFB
        g = I64(fb - lpf * NFB) * 128 + I64(tid)
        _fin_role(
            wdlb,
            wdet,
            wdeb,
            pcnt,
            plb,
            odlb,
            odet,
            odeb,
            wpK,
            wpV,
            wMeta,
            pdk,
            pdv,
            HD,
            LP,
            CAPT,
            CAPE,
            N,
            TC,
            P,
            scale,
            ksl,
            ksp,
            ksh,
            ksr,
            vsl,
            vsp,
            vsh,
            vsr,
            g,
            lpf,
            tmma_s,
        )


@cute.jit
def _rowfin_host(
    wdx: cute.Pointer,
    wk: cute.Pointer,
    prp: cute.Pointer,
    pcols: cute.Pointer,
    wCM: cute.Pointer,
    pdq: cute.Pointer,
    N: I32,
    NP: I32,
    T: I32,
    HD: I32,
    P: I32,
    CAPT: I32,
    scale: F32,
    qsl: I64,
    qsp: I64,
    qsh: I64,
    qsr: I64,
    wdlb: cute.Pointer,
    wdet: cute.Pointer,
    wdeb: cute.Pointer,
    pcnt: cute.Pointer,
    plb: cute.Pointer,
    odlb: cute.Pointer,
    odet: cute.Pointer,
    odeb: cute.Pointer,
    wpK: cute.Pointer,
    wpV: cute.Pointer,
    wMeta: cute.Pointer,
    pdk: cute.Pointer,
    pdv: cute.Pointer,
    LP: I32,
    CAPE: I32,
    TC: I32,
    ksl: I64,
    ksp: I64,
    ksh: I64,
    ksr: I64,
    vsl: I64,
    vsp: I64,
    vsh: I64,
    vsr: I64,
    NROW: I32,
    NFB: I32,
    stream: cuda.CUstream,
    RH: cutlass.Constexpr[int],
    NQ: cutlass.Constexpr[int],
    VEC: cutlass.Constexpr[int],
):
    op = warp.MmaF16BF16Op(BF16, F32, (16, 8, 16))
    tmma_r = cute.make_tiled_mma(op, (4, 1, 1), permutation_mnk=(64, 16, 16))
    tmma_s = cute.make_tiled_mma(op, (2, 2, 1), permutation_mnk=(32, 16, 16))
    _rowfin_kernel(
        wdx,
        wk,
        prp,
        pcols,
        wCM,
        pdq,
        N,
        NP,
        T,
        HD,
        P,
        CAPT,
        scale,
        qsl,
        qsp,
        qsh,
        qsr,
        wdlb,
        wdet,
        wdeb,
        pcnt,
        plb,
        odlb,
        odet,
        odeb,
        wpK,
        wpV,
        wMeta,
        pdk,
        pdv,
        LP,
        CAPE,
        TC,
        ksl,
        ksp,
        ksh,
        ksr,
        vsl,
        vsp,
        vsh,
        vsr,
        NROW,
        NFB,
        tmma_r,
        tmma_s,
        RH,
        NQ,
        VEC,
    ).launch(grid=[NROW + NFB * LP, 1, 1], block=[NTHR, 1, 1], stream=stream)


_compiled = {}
_ARENA = {}


def _p(t, dtype, align=4):
    return make_ptr(dtype, t.data_ptr(), GM, assumed_align=align)


def _get_ws(key, shape, dtype, dev):
    k = (key, tuple(shape), dtype, dev)
    w = _ARENA.get(k)
    if w is None:
        w = torch.empty(shape, dtype=dtype, device=dev)
        _ARENA[k] = w
    return w


def _get_zero_ws(key, shape, dtype, dev):
    k = (key, tuple(shape), dtype, dev)
    w = _ARENA.get(k)
    if w is None:
        w = torch.zeros(shape, dtype=dtype, device=dev)
        _ARENA[k] = w
    return w


_side = {}


def _fork(dev):
    k = str(dev)
    c = _side.get(k)
    if c is None:
        c = (torch.cuda.Stream(device=dev), torch.cuda.Event(), torch.cuda.Event())
        _side[k] = c
    side, ev_f, ev_j = c
    ev_f.record(torch.cuda.current_stream(dev))
    side.wait_event(ev_f)
    return side, ev_j


def _join(dev, side, ev_j):
    ev_j.record(side)
    torch.cuda.current_stream(dev).wait_event(ev_j)


_sms = {}


def _pick_rh(T, HD, LP, nsm):
    if T == 8 and HD == 12 and LP == 1:
        return 64
    if T == 21 and HD == 4 and LP == 1:
        return 64
    if T == 63 and HD == 4 and LP == 1:
        return 128
    ctas = T * HD * 2 * LP
    if ctas >= 800:
        return 128
    w64 = 2 * ctas / float(3 * nsm)
    if 1.0 < w64 <= 1.3:
        return 128
    return 64


def _num_sms(dev):
    k = str(dev)
    n = _sms.get(k)
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _sms[k] = n
    return n


def _compile(name, fn, args):
    c = _compiled.get(name)
    if c is None:
        c = cute.compile(fn, *args)
        _compiled[name] = c
    return c
