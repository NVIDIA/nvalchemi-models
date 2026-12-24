# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as _sm100
import periodic_base as base
import torch
from cutlass import Boolean, Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import OperandMajorMode as _OMM
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu import tcgen05 as _tc05

HD = 12
HDS = (4, 8, 12)
HL = 12
DH_ = 128
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
_CM_KNEE = 8.0
_CM_W = 2.0
_CM_K = -2.0 * LOG2E / _CM_W
_CM_FAR = 26.0
_CM_K2 = _CM_KNEE * LOG2E
_CM_F2 = _CM_FAR * LOG2E
DT_M = 128
DT_N = 32
DT_TMEM = 512
NWG = 4
KQ = DT_N // NWG
DT_NT = NWG * DT_M + 128 + 128
DT_RS, DT_RP, DT_RM = (96, 40, 40)
DT_PAIRS = ((0, 2), (1, 1), (0, 1), (2, 0), (1, 0), (0, 0))
DT_KS = 4
DT_VS = 3
IMG = 3 * DT_N * DH_
LMAX = 1024
MAX_ROWS = 64 * LMAX
PW = 132
NSOFT = NWG * DT_M
NCH = (LMAX + NWG * DT_M - 1) // (NWG * DT_M)
MB_KERNEL, MB_KE = (0, DT_KS)
MB_VF, MB_VE = (2 * DT_KS, 2 * DT_KS + DT_VS)
MB_SF, MB_SE = (2 * DT_KS + 2 * DT_VS, 2 * DT_KS + 2 * DT_VS + 2)
MB_PF, MB_OF, MB_QF = (MB_SE + 2, MB_SE + 4, MB_SE + 6)
MB_N = MB_QF + 1
DT_SMEM = (
    1024
    + (DT_KS + DT_VS) * IMG * 2
    + 2 * DT_M * DT_N * 4
    + NWG * DT_M * 4
    + 4 * LMAX * 4
    + 128
    + 256
)
if not DT_SMEM <= 232448:
    raise AssertionError("assertion failed: DT_SMEM <= 232448")


def _unpack_bf16x2(pk, n):
    w32 = cute.make_tensor(cute.recast_ptr(pk.iterator, dtype=Int32), cute.make_layout(n // 2))
    f = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    fi = cute.make_tensor(cute.recast_ptr(f.iterator, dtype=Int32), cute.make_layout(n))
    for p in range(n // 2):
        w = w32[p]
        fi[2 * p] = w << 16
        fi[2 * p + 1] = w & Int32(-65536)
    return f.load()


def _sub_packed(a, b, n):
    ar = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    br = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    rr = cute.make_rmem_tensor(cute.make_layout(n), Float32)
    ar.store(a)
    br.store(b)
    m1 = Float32(-1.0)
    for p in range(n // 2):
        rr[2 * p], rr[2 * p + 1] = cute.arch.fma_packed_f32x2(
            (br[2 * p], br[2 * p + 1]), (m1, m1), (ar[2 * p], ar[2 * p + 1])
        )
    return rr.load()


def _split3_ssa(x):
    """x (fp32) = hi + mid + lo: hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid) (exact residuals)."""
    n = cute.size(x.shape)
    lay = cute.make_layout(n)
    hb = cute.make_rmem_tensor(lay, cutlass.BFloat16)
    hb.store(x.to(cutlass.BFloat16))
    r1 = _sub_packed(x, _unpack_bf16x2(hb, n), n)
    mb = cute.make_rmem_tensor(lay, cutlass.BFloat16)
    mb.store(r1.to(cutlass.BFloat16))
    r2 = _sub_packed(r1, _unpack_bf16x2(mb, n), n)
    lo = r2.to(cutlass.BFloat16)
    return (hb.load(), mb.load(), lo)


@cute.jit
def cut_cap(x):
    """cap(x), fp32, natural units: x for |x| <= 8, else sign(x) (8 + 2 tanh((|x| - 8) / 2))."""
    c = x
    ax = cute.arch.fmax(x, -x)
    if ax > Float32(_CM_KNEE):
        e = cute.math.exp2((ax - Float32(_CM_KNEE)) * Float32(_CM_K))
        r = cute.math.rcp(Float32(1.0) + e, approx=True)
        y = Float32(_CM_KNEE) + Float32(_CM_W) * ((Float32(1.0) - e) * r)
        c = y if x >= Float32(0.0) else -y
    return c


@cute.jit
def cut_cap_l2(x2):
    """log2(e) cap(x2 ln 2) of a LOG2-unit score x2 (x2 itself inside the knee)."""
    ax2 = cute.arch.fmax(x2, -x2)
    c = x2
    if ax2 > Float32(_CM_K2):
        c = cut_cap(x2 * Float32(LN2)) * Float32(LOG2E)
    return c


@cute.jit
def cut_cap_band(x2: Float32) -> Boolean:
    """Whether x2 lies in the cap's curved band knee < |x| <= _CM_FAR (where the MUFU path is needed)."""
    ax2 = cute.arch.fmax(x2, -x2)
    return (ax2 > Float32(_CM_K2)) & (ax2 <= Float32(_CM_F2))


@cute.jit
def cut_cap_l2_clamp(x2: Float32) -> Float32:
    """cut_cap_l2(x2) for a score outside the curved band: the identity below the knee, +-10 log2 e past _CM_FAR."""
    yl = Float32(_CM_KNEE + _CM_W) * Float32(LOG2E)
    return cute.arch.fmin(cute.arch.fmax(x2, -yl), yl)


class _Prep:
    def __init__(self, hd):
        self.hd = hd

    @cute.jit
    def __call__(
        self,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mLB: cute.Tensor,
        mOff: cute.Tensor,
        mCnt: cute.Tensor,
        mKi: cute.Tensor,
        mVi: cute.Tensor,
        mFlag: cute.Tensor,
        N: Int32,
        P: Int32,
        NL: Int32,
        capt: Int32,
        k_sL: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int64,
        v_sL: Int64,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int64,
        stream,
    ):
        NB = (N + DT_N - 1) // DT_N
        nunit = NL * P * self.hd * NB
        nsplit = (nunit + 1) // 2
        nflag = (NL * P * capt + 7) // 8
        self.kernel(
            mK,
            mV,
            mLB,
            mOff,
            mCnt,
            mKi,
            mVi,
            mFlag,
            N,
            P,
            capt,
            NB,
            nunit,
            nsplit,
            NL * P,
            k_sL,
            k_sP,
            k_sH,
            k_sN,
            v_sL,
            v_sP,
            v_sH,
            v_sN,
        ).launch(grid=[nsplit + nflag, 1, 1], block=[256, 1, 1], stream=stream)

    @cute.jit
    def load_rows(
        self,
        mX: cute.Tensor,
        xbase: Int64,
        x_sN: Int64,
        blk: Int32,
        N: Int32,
        ptid: Int32,
        xs: cute.Tensor,
    ):
        """This thread's 4 rows x (4 + 4) fp32 of a 32-key block (zeros past N), all loads in flight together."""
        prq = ptid // 16
        c4 = ptid % 16 * 4
        xs.fill(0.0)
        for it in cutlass.range_constexpr(4):
            key = blk * DT_N + 4 * prq + it
            if key < N:
                roff = xbase + Int64(key) * x_sN
                for hc in cutlass.range_constexpr(2):
                    cute.make_tensor(xs.iterator + 8 * it + 4 * hc, cute.make_layout(4)).store(
                        cute.make_tensor(
                            mX.iterator + cute.assume(roff + Int64(c4 + 64 * hc), divby=4),
                            cute.make_layout(4),
                        ).load()
                    )

    @cute.jit
    def split_one(self, xa: cute.Tensor, mXi: cute.Tensor, ibase: Int64, ptid: Int32):
        prq = ptid // 16
        pl16 = ptid % 16
        uq = pl16 >> 1
        hoff = 4 * (pl16 & Int32(1))
        for it in cutlass.range_constexpr(4):
            rr = 4 * prq + it
            pcs = _split3_ssa(cute.make_tensor(xa.iterator + 8 * it, cute.make_layout(8)).load())
            o = 64 * rr + 8 * (uq ^ rr & Int32(7)) + hoff
            for pc in cutlass.range_constexpr(3):
                pr = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
                pr.store(pcs[pc])
                for hc in cutlass.range_constexpr(2):
                    dst = cute.make_tensor(
                        mXi.iterator
                        + cute.assume(ibase + Int64(o + 2048 * hc + 4096 * pc), divby=4),
                        cute.make_layout(4),
                    )
                    dst.store(cute.make_tensor(pr.iterator + 4 * hc, cute.make_layout(4)).load())

    @cute.kernel
    def kernel(
        self,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mLB: cute.Tensor,
        mOff: cute.Tensor,
        mCnt: cute.Tensor,
        mKi: cute.Tensor,
        mVi: cute.Tensor,
        mFlag: cute.Tensor,
        N: Int32,
        P: Int32,
        capt: Int32,
        NB: Int32,
        nunit: Int32,
        nsplit: Int32,
        nlp: Int32,
        k_sL: Int64,
        k_sP: Int64,
        k_sH: Int64,
        k_sN: Int64,
        v_sL: Int64,
        v_sP: Int64,
        v_sH: Int64,
        v_sN: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        if bid < nsplit:
            unit = 2 * bid + (tidx >> 7)
            if unit < nunit:
                ptid = tidx & Int32(127)
                blk = unit % NB
                r = unit // NB
                h = r % self.hd
                lp = r // self.hd
                ly = lp // P
                pk = lp - ly * P
                ibase = Int64(unit) * Int64(IMG)
                kbase = Int64(ly) * k_sL + Int64(pk) * k_sP + Int64(h) * k_sH
                vbase = Int64(ly) * v_sL + Int64(pk) * v_sP + Int64(h) * v_sH
                xk = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                xv = cute.make_rmem_tensor(cute.make_layout(32), Float32)
                self.load_rows(mK, kbase, k_sN, blk, N, ptid, xk)
                self.load_rows(mV, vbase, v_sN, blk, N, ptid, xv)
                self.split_one(xk, mKi, ibase, ptid)
                self.split_one(xv, mVi, ibase, ptid)
        else:
            wid = tidx // 32
            lane = tidx % 32
            g = (bid - nsplit) * 8 + wid
            lp = g // capt
            idx = g - lp * capt
            if lp < nlp:
                nnz = cute.math.min(mCnt[Int64(lp) * Int64(3)], capt)
                if idx < nnz:
                    ob = Int64(lp) * Int64(capt + 1) + Int64(idx)
                    found = mOff[ob + Int64(1)] > mOff[ob]
                    tb = Int64(g) * Int64(DT_M * DT_N)
                    for ub in cutlass.range_constexpr(DT_M * DT_N // 512):
                        if not found:
                            mx = Float32(-3e38)
                            for u in cutlass.range_constexpr(4):
                                v4 = cute.make_tensor(
                                    mLB.iterator
                                    + cute.assume(
                                        tb + Int64(512 * ub + 128 * u + 4 * lane), divby=4
                                    ),
                                    cute.make_layout(4),
                                ).load()
                                for e in cutlass.range_constexpr(4):
                                    mx = cute.arch.fmax(mx, v4[e])
                            found = cute.arch.vote_any_sync(mx > Float32(-5e29))
                    if lane == 0:
                        mFlag[Int64(g)] = Int32(1) if found else Int32(0)


class _PeriodicTC:
    def __init__(self, ent_pf, ent_b, hd):
        self.ent_pf = ent_pf
        self.ent_b = ent_b
        self.hd = hd

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKi: cute.Tensor,
        mVi: cute.Tensor,
        mPrm: cute.Tensor,
        mFlag: cute.Tensor,
        mRP: cute.Tensor,
        mCols: cute.Tensor,
        mLB: cute.Tensor,
        mOff: cute.Tensor,
        mPair: cute.Tensor,
        mT: cute.Tensor,
        mB: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mPart: cute.Tensor,
        scale: Float32,
        N: Int32,
        P: Int32,
        NL: Int32,
        capt: Int32,
        cape: Int32,
        nsplit: Int32,
        q_sL: Int64,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        l_sP: Int64,
        l_sH: Int64,
        hd0: Int64,
        stream,
    ):
        bf16 = cutlass.BFloat16
        mma_qk = _sm100.make_trivial_tiled_mma(
            bf16,
            bf16,
            _OMM.K,
            _OMM.K,
            Float32,
            _tc05.CtaGroup.ONE,
            (DT_M, DT_N),
            _tc05.OperandSource.TMEM,
        )
        mma_pv = _sm100.make_trivial_tiled_mma(
            bf16,
            bf16,
            _OMM.K,
            _OMM.MN,
            Float32,
            _tc05.CtaGroup.ONE,
            (DT_M, DH_),
            _tc05.OperandSource.TMEM,
        )
        sK_layout = _sm100.make_smem_layout(_OMM.K, (DT_N, DH_), bf16, 3 * DT_KS)
        sV_layout = _sm100.make_smem_layout(_OMM.MN, (DH_, DT_N), bf16, 3 * DT_VS)
        T = (N + DT_M - 1) // DT_M
        self.kernel(
            mQ,
            mKi,
            mVi,
            mPrm,
            mFlag,
            mRP,
            mCols,
            mLB,
            mOff,
            mPair,
            mT,
            mB,
            mO,
            mLSE,
            mPart,
            scale,
            N,
            P,
            capt,
            cape,
            nsplit,
            q_sL,
            q_sP,
            q_sH,
            q_sN,
            o_sP,
            o_sN,
            o_sH,
            l_sP,
            l_sH,
            hd0,
            mma_qk,
            mma_pv,
            sK_layout,
            sV_layout,
        ).launch(
            grid=[NL * P * self.hd * T * nsplit, 1, 1],
            block=[DT_NT, 1, 1],
            smem=DT_SMEM,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    @cute.jit
    def issue_qk(self, tCtS: cute.Tensor, tCtQ: cute.Tensor, tCsK: cute.Tensor, kbuf: Int32):
        """S = Q K[kbuf]^T as three independent partial accumulators over k16 steps {0-2}, {3-5}, {6-7} (six piece products per k16 step, small first), issued interleaved so consecutive UMMAs rarely share an accumulator."""
        mma_qk = _sm100.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OMM.K,
            _OMM.K,
            Float32,
            _tc05.CtaGroup.ONE,
            (DT_M, DT_N),
            _tc05.OperandSource.TMEM,
        )
        for k3 in cutlass.range_constexpr(3):
            for ip in cutlass.range_constexpr(6):
                pa, pb = DT_PAIRS[ip]
                for cpart in cutlass.range_constexpr(3):
                    kk = 3 * cpart + k3
                    if const_expr(kk < 8):
                        tS = tCtS[None, None, None, cpart]
                        mma_qk.set(_tc05.Field.ACCUMULATE, not (k3 == 0 and ip == 0))
                        cute.gemm(
                            mma_qk,
                            tS,
                            tCtQ[None, None, kk, pa],
                            tCsK[None, None, kk, pb + 3 * kbuf],
                            tS,
                        )

    @cute.jit
    def issue_pv(
        self,
        tCtO: cute.Tensor,
        tAtP: cute.Tensor,
        tCsV: cute.Tensor,
        vbuf: Int32,
        pbuf: Int32,
        acc0: Boolean,
    ):
        """O += P V[vbuf] (12 UMMAs: six piece products per k16 step, small first); acc0 False starts O."""
        mma_pv = _sm100.make_trivial_tiled_mma(
            cutlass.BFloat16,
            cutlass.BFloat16,
            _OMM.K,
            _OMM.MN,
            Float32,
            _tc05.CtaGroup.ONE,
            (DT_M, DH_),
            _tc05.OperandSource.TMEM,
        )
        for kk in cutlass.range_constexpr(DT_N // 16):
            for ip in cutlass.range_constexpr(6):
                pa, pb = DT_PAIRS[ip]
                if const_expr(kk == 0 and ip == 0):
                    mma_pv.set(_tc05.Field.ACCUMULATE, acc0)
                else:
                    mma_pv.set(_tc05.Field.ACCUMULATE, True)
                cute.gemm(
                    mma_pv,
                    tCtO,
                    tAtP[None, None, kk, pa + 3 * pbuf],
                    tCsV[None, None, kk, pb + 3 * vbuf],
                    tCtO,
                )

    @cute.jit
    def load_lb(self, mLB: cute.Tensor, tile: Int64, lt: Int32, sh: Int32, dst: cute.Tensor):
        """lb[tile][row lt][KQ sh .. KQ sh + KQ - 1] (this thread's key quarter) -> registers."""
        src = tile * Int64(DT_M * DT_N) + Int64(lt * DT_N + KQ * sh)
        for u in cutlass.range_constexpr(KQ // 4):
            cute.make_tensor(dst.iterator + 4 * u, cute.make_layout(4)).store(
                cute.make_tensor(
                    mLB.iterator + cute.assume(src + Int64(4 * u), divby=4), cute.make_layout(4)
                ).load()
            )

    @cute.jit
    def load_ent(
        self,
        mPair: cute.Tensor,
        mT: cute.Tensor,
        mB: cute.Tensor,
        ebase: Int64,
        e_lo: Int32,
        e_hi: Int32,
        stid: Int32,
        epr: cute.Tensor,
        etr: cute.Tensor,
        ebr: cute.Tensor,
    ):
        """The prefetched entries of this thread's stride in a block's band-entry range."""
        ne = e_hi - e_lo
        nr = ne - stid
        gb = ebase + Int64(e_lo + stid)
        for j in cutlass.range_constexpr(self.ent_pf):
            if ne > NSOFT * j:
                if nr > NSOFT * j:
                    epr[j] = mPair[gb + Int64(NSOFT * j)]
                    etr[j] = mT[gb + Int64(NSOFT * j)]
                    ebr[j] = mB[gb + Int64(NSOFT * j)]

    @cute.jit
    def scatter(self, sCP: cute.Tensor, pr: Int32, te: Float32, be: Float32, nm: Float32):
        """p[r, c] += 2^(t c2[r, c] + b2 - m_ref) for the entry's pair (r, c) = (pr >> 5, pr & 31)."""
        r = pr >> 5
        c = pr & Int32(31)
        so = r * DT_N + 4 * (c >> 2 ^ r & Int32(7)) + (c & Int32(3))
        x = te * sCP[so] + be + nm
        cute.arch.atomic_add(sCP.iterator + (DT_M * DT_N + so), cute.math.exp2(x, fastmath=True))

    @cute.jit
    def produce(
        self,
        bulk: cute.CopyAtom,
        mXi: cute.Tensor,
        ibase: Int64,
        sXp: cute.Pointer,
        sCb: cute.Tensor,
        mbar: cute.Pointer,
        MF: cutlass.Constexpr[int],
        ME: cutlass.Constexpr[int],
        NS: cutlass.Constexpr[int],
        total: Int32,
        lane: Int32,
    ):
        """One warp: the split image of every live block -> its stage (one bulk copy each, mbarrier tx)."""
        for t in cutlass.range(total, unroll=1):
            s = t % NS
            if t >= NS:
                cute.arch.mbarrier_wait(mbar + ME + s, t // NS & 1 ^ 1)
            cb = sCb[t]
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(mbar + MF + s, IMG * 2)
                src = cute.make_tensor(
                    mXi.iterator + cute.assume(ibase + Int64(cb) * Int64(IMG), divby=8),
                    cute.make_layout(IMG),
                )
                dst = cute.make_tensor(sXp + s * IMG, cute.make_layout(IMG))
                cute.copy(bulk, src, dst, mbar_ptr=mbar + MF + s)

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKi: cute.Tensor,
        mVi: cute.Tensor,
        mPrm: cute.Tensor,
        mFlag: cute.Tensor,
        mRP: cute.Tensor,
        mCols: cute.Tensor,
        mLB: cute.Tensor,
        mOff: cute.Tensor,
        mPair: cute.Tensor,
        mT: cute.Tensor,
        mB: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mPart: cute.Tensor,
        scale: Float32,
        N: Int32,
        P: Int32,
        capt: Int32,
        cape: Int32,
        nsplit: Int32,
        q_sL: Int64,
        q_sP: Int64,
        q_sH: Int64,
        q_sN: Int64,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        l_sP: Int64,
        l_sH: Int64,
        hd0: Int64,
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lin, _, _ = cute.arch.block_idx()
        T = (N + DT_M - 1) // DT_M
        NB = (N + DT_N - 1) // DT_N
        sp = lin % nsplit
        lin2 = lin // nsplit
        qt = lin2 % T
        rest = lin2 // T
        h = rest % self.hd
        lp = rest // self.hd
        ly = lp // P
        pk = lp - ly * P
        bf16 = cutlass.BFloat16
        wid = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        smem = cutlass.utils.SmemAllocator()
        sK = smem.allocate_tensor(bf16, sK_layout.outer, 1024, sK_layout.inner)
        sV = smem.allocate_tensor(bf16, sV_layout.outer, 1024, sV_layout.inner)
        sCP = smem.allocate_tensor(Float32, cute.make_layout(2 * DT_M * DT_N), 16)
        sXm = smem.allocate_tensor(Float32, cute.make_layout(NWG * DT_M), 16)
        sList = smem.allocate_tensor(Int32, cute.make_layout(LMAX), 16)
        sCb = smem.allocate_tensor(Int32, cute.make_layout(LMAX), 16)
        sE0 = smem.allocate_tensor(Int32, cute.make_layout(LMAX), 16)
        sE1 = smem.allocate_tensor(Int32, cute.make_layout(LMAX), 16)
        sWc = smem.allocate_tensor(Int32, cute.make_layout(NCH * 4 * NWG), 16)
        mbar = smem.allocate_array(Int64, MB_N)
        tptr_s = smem.allocate_array(Int32, 1)
        if wid == 0:
            cute.arch.alloc_tmem(DT_TMEM, tptr_s)
            cute.arch.relinquish_tmem_alloc_permit()
        if tidx < MB_N:
            bid = tidx
            expected = Int32(NSOFT)
            if bid < MB_KE:
                expected = Int32(1)
            elif bid < MB_VF:
                expected = Int32(1)
            elif bid < MB_VE:
                expected = Int32(1)
            elif bid < MB_SF:
                expected = Int32(1)
            elif bid < MB_SE:
                expected = Int32(1)
            elif bid < MB_OF:
                expected = Int32(NSOFT)
            elif bid < MB_QF:
                expected = Int32(1)
            cute.arch.mbarrier_init(mbar + bid, expected)
        cute.arch.mbarrier_init_fence()
        r0 = qt * DT_M
        lp64 = Int64(lp)
        rp_base = lp64 * Int64(T + 1)
        idx0 = mRP[rp_base + Int64(qt)]
        kept = mRP[rp_base + Int64(qt + 1)] - idx0
        kept = cute.math.max(cute.math.min(kept, capt - idx0), Int32(0))
        tbase = lp64 * Int64(capt)
        obase = lp64 * Int64(capt + 1)
        ebase = lp64 * Int64(cape)
        pcol = cute.make_rmem_tensor(cute.make_layout(NCH), Int32)
        pe0 = cute.make_rmem_tensor(cute.make_layout(NCH), Int32)
        pe1 = cute.make_rmem_tensor(cute.make_layout(NCH), Int32)
        for c in cutlass.range_constexpr(NCH):
            pcol[c] = Int32(0)
            pe0[c] = Int32(0)
            pe1[c] = Int32(0)
            ec = Int32(c * NSOFT) + tidx
            if (tidx < NSOFT) & (ec < kept):
                pcol[c] = mCols[tbase + Int64(idx0 + ec)]
                pe0[c] = mOff[obase + Int64(idx0 + ec)].to(Int32)
                pe1[c] = mOff[obase + Int64(idx0 + ec + 1)].to(Int32)
        cute.arch.barrier()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tptr_s)
        tmem = cutlass.utils.TmemBufferPool(tmem_ptr, DT_TMEM)
        tCtQ = tmem.allocate_tensor(
            mma_qk.make_fragment_A(mma_qk.partition_shape_A((DT_M, DH_, 3))).layout, bf16
        )
        tCtS = tmem.allocate_tensor(
            mma_qk.make_fragment_C(mma_qk.partition_shape_C((DT_M, DT_N, 3))).layout, Float32
        )
        tAtP = tmem.allocate_tensor(
            mma_pv.make_fragment_A(mma_pv.partition_shape_A((DT_M, DT_N, 6))).layout, bf16
        )
        tCtO = tmem.allocate_tensor(
            mma_pv.make_fragment_C(mma_pv.partition_shape_C((DT_M, DH_))).layout, Float32
        )
        thr_qk = mma_qk.get_slice(0)
        thr_pv = mma_pv.get_slice(0)
        tCsK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
        tCsV = thr_pv.make_fragment_B(thr_pv.partition_B(sV))
        lt = tidx % DT_M
        ld_s_atom = cute.make_copy_atom(_tc05.Ld32x32bOp(_tc05.Repetition(KQ)), Float32)
        ld_s = _tc05.make_tmem_copy(ld_s_atom, tCtS[None, None, None, 0]).get_slice(lt)
        tStS = ld_s.partition_S(tCtS)
        st_p_atom = cute.make_copy_atom(_tc05.St32x32bOp(_tc05.Repetition(KQ // 2)), bf16)
        st_p = _tc05.make_tmem_copy(st_p_atom, tAtP[None, None, 0, 0]).get_slice(lt)
        tPtP = st_p.partition_D(tAtP)
        st_q_atom = cute.make_copy_atom(_tc05.St32x32bOp(_tc05.Repetition(16)), bf16)
        st_q = _tc05.make_tmem_copy(st_q_atom, tCtQ[None, None, None, 0]).get_slice(lt)
        tQtQ = st_q.partition_D(tCtQ)
        rQ_shape = st_q.partition_S(tCtQ[None, None, None, 0])[None, None, None, 0].shape
        ld_o_atom = cute.make_copy_atom(_tc05.Ld32x32bOp(_tc05.Repetition(32)), Float32)
        ld_o = _tc05.make_tmem_copy(ld_o_atom, tCtO).get_slice(lt)
        tOtO = ld_o.partition_S(tCtO)
        rOa = cute.make_rmem_tensor(ld_o.partition_D(tCtO)[None, 0, None, None].shape, Float32)
        if wid < 4 * NWG:
            sh = wid // 4
            irow = cute.math.min(r0 + lt, N - 1)
            qrow = Int64(ly) * q_sL + Int64(pk) * q_sP + Int64(h) * q_sH + Int64(irow) * q_sN
            rq0 = cute.make_rmem_tensor(rQ_shape, bf16)
            rq1 = cute.make_rmem_tensor(rQ_shape, bf16)
            rq2 = cute.make_rmem_tensor(rQ_shape, bf16)
            rqs = (rq0, rq1, rq2)
            xq = cute.make_rmem_tensor(cute.make_layout(32), Float32)
            for u in cutlass.range_constexpr(8):
                cute.make_tensor(xq.iterator + 4 * u, cute.make_layout(4)).store(
                    cute.make_tensor(
                        mQ.iterator + cute.assume(qrow + Int64(32 * sh + 4 * u), divby=4),
                        cute.make_layout(4),
                    ).load()
                )
            pq = _split3_ssa(xq.load())
            for pc in cutlass.range_constexpr(3):
                cute.make_tensor(rqs[pc].iterator, cute.make_layout(32)).store(pq[pc])
            for pc in cutlass.range_constexpr(3):
                cute.copy(st_q_atom, rqs[pc], tQtQ[None, None, None, sh, pc])
            cute.arch.fence_view_async_tmem_store()
            cute.arch.mbarrier_arrive(mbar + MB_QF)
        cute.arch.griddepcontrol_wait()
        fls = cute.make_rmem_tensor(cute.make_layout(NCH), Int32)
        bals = []
        for c in cutlass.range_constexpr(NCH):
            fls[c] = Int32(0)
            ec = Int32(c * NSOFT) + tidx
            if (tidx < NSOFT) & (ec < kept):
                fls[c] = mFlag[tbase + Int64(idx0 + ec)]
            bals.append(cute.arch.vote_ballot_sync(fls[c] != Int32(0)))
            if wid < 4 * NWG:
                if lane == 0:
                    sWc[c * 4 * NWG + wid] = cute.arch.popc(bals[c])
        cute.arch.barrier()
        nlive = Int32(0)
        for w2 in cutlass.range_constexpr(NCH * 4 * NWG):
            nlive = nlive + sWc[w2]
        t0 = sp * nlive // nsplit
        total = (sp + 1) * nlive // nsplit - t0
        cbase = Int32(0)
        for c in cutlass.range_constexpr(NCH):
            woff = Int32(0)
            ctot = Int32(0)
            for w2 in cutlass.range_constexpr(4 * NWG):
                cw = sWc[c * 4 * NWG + w2]
                if Int32(w2) < wid:
                    woff = woff + cw
                ctot = ctot + cw
            pos = cbase + woff + cute.arch.popc(bals[c] & cute.arch.lanemask_lt()) - t0
            if (fls[c] != Int32(0)) & (pos >= Int32(0)) & (pos < total):
                sList[pos] = idx0 + Int32(c * NSOFT) + tidx
                sCb[pos] = pcol[c]
                sE0[pos] = pe0[c]
                sE1[pos] = pe1[c]
            cbase = cbase + ctot
        cute.arch.barrier()
        if wid < 4 * NWG:
            cute.arch.warpgroup_reg_alloc(DT_RS)
            sh = wid // 4
            i = r0 + lt
            irow = cute.math.min(i, N - 1)
            m2 = mPrm[Int64(ly) * Int64(16) + Int64(7)] * Float32(LOG2E)
            scale2 = scale * Float32(LOG2E)
            m_ref = Float32(_CM_KNEE + _CM_W) * Float32(LOG2E) + cute.arch.fmax(m2, Float32(0.0))
            nm = -m_ref
            row_sum = Float32(0.0)
            rS0 = cute.make_rmem_tensor(((KQ, 1), 1, 1), Float32)
            rS1 = cute.make_rmem_tensor(((KQ, 1), 1, 1), Float32)
            rS2 = cute.make_rmem_tensor(((KQ, 1), 1, 1), Float32)
            rP0 = cute.make_rmem_tensor(((KQ, 1), 1), bf16)
            rP1 = cute.make_rmem_tensor(((KQ, 1), 1), bf16)
            rP2 = cute.make_rmem_tensor(((KQ, 1), 1), bf16)
            rPs = (rP0, rP1, rP2)
            lg = cute.make_rmem_tensor(cute.make_layout(KQ), Float32)
            lbr = cute.make_rmem_tensor(cute.make_layout(KQ), Float32)
            ent_r = max(self.ent_pf, self.ent_b)
            epr = cute.make_rmem_tensor(cute.make_layout(ent_r), Int32)
            etr = cute.make_rmem_tensor(cute.make_layout(ent_r), Float32)
            ebr = cute.make_rmem_tensor(cute.make_layout(ent_r), Float32)
            stid = tidx
            lsw = lt & Int32(7)
            e_lo = Int32(0)
            e_hi = Int32(0)
            if total > 0:
                id0 = sList[0]
                self.load_lb(mLB, tbase + Int64(id0), lt, sh, lbr)
                e_lo = sE0[0]
                e_hi = sE1[0]
                self.load_ent(mPair, mT, mB, ebase, e_lo, e_hi, stid, epr, etr, ebr)
            for t in cutlass.range(total, unroll=1):
                cute.arch.mbarrier_wait(mbar + MB_SF, t & 1)
                cute.copy(ld_s_atom, tStS[None, sh, None, None, 0], rS0)
                cute.copy(ld_s_atom, tStS[None, sh, None, None, 1], rS1)
                cute.copy(ld_s_atom, tStS[None, sh, None, None, 2], rS2)
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(mbar + MB_SE)
                s0f = cute.make_tensor(rS0.iterator, cute.make_layout(KQ))
                s1f = cute.make_tensor(rS1.iterator, cute.make_layout(KQ))
                s2f = cute.make_tensor(rS2.iterator, cute.make_layout(KQ))
                amax = Float32(0.0)
                for c2 in cutlass.range_constexpr(KQ // 2):
                    sa, sb2 = cute.arch.add_packed_f32x2(
                        (s0f[2 * c2], s0f[2 * c2 + 1]), (s1f[2 * c2], s1f[2 * c2 + 1])
                    )
                    sa, sb2 = cute.arch.add_packed_f32x2((sa, sb2), (s2f[2 * c2], s2f[2 * c2 + 1]))
                    sa, sb2 = cute.arch.mul_packed_f32x2((sa, sb2), (scale2, scale2))
                    s0f[2 * c2] = sa
                    s0f[2 * c2 + 1] = sb2
                    amax = cute.arch.fmax(
                        amax, cute.arch.fmax(cute.arch.fmax(sa, -sa), cute.arch.fmax(sb2, -sb2))
                    )
                if cute.arch.vote_any_sync(amax > Float32(_CM_K2)):
                    for e in cutlass.range_constexpr(KQ):
                        s0f[e] = cut_cap_l2(s0f[e])
                for c2 in cutlass.range_constexpr(KQ // 2):
                    ta_, tb_ = cute.arch.add_packed_f32x2(
                        (s0f[2 * c2], s0f[2 * c2 + 1]), (lbr[2 * c2], lbr[2 * c2 + 1])
                    )
                    ta_, tb_ = cute.arch.add_packed_f32x2((ta_, tb_), (nm, nm))
                    lg[2 * c2] = cute.math.exp2(ta_, fastmath=True)
                    lg[2 * c2 + 1] = cute.math.exp2(tb_, fastmath=True)
                n_lo = e_hi
                n_hi = e_hi
                if t + 1 < total:
                    idn = sList[t + 1]
                    self.load_lb(mLB, tbase + Int64(idn), lt, sh, lbr)
                    n_lo = sE0[t + 1]
                    n_hi = sE1[t + 1]
                if e_hi > e_lo:
                    for k in cutlass.range_constexpr(KQ // 4):
                        so = lt * DT_N + 4 * (KQ // 4 * sh + k ^ lsw)
                        cute.make_tensor(
                            sCP.iterator + cute.assume(so, divby=4), cute.make_layout(4)
                        ).store(cute.make_tensor(s0f.iterator + 4 * k, cute.make_layout(4)).load())
                        cute.make_tensor(
                            sCP.iterator + cute.assume(DT_M * DT_N + so, divby=4),
                            cute.make_layout(4),
                        ).store(cute.make_tensor(lg.iterator + 4 * k, cute.make_layout(4)).load())
                    cute.arch.barrier(barrier_id=1, number_of_threads=NSOFT)
                    ne = e_hi - e_lo
                    nr = ne - stid
                    for j in cutlass.range_constexpr(self.ent_pf):
                        if ne > NSOFT * j:
                            if nr > NSOFT * j:
                                self.scatter(sCP, epr[j], etr[j], ebr[j], nm)
                    for eb in cutlass.range(
                        e_lo + NSOFT * self.ent_pf, e_hi, NSOFT * self.ent_b, unroll=1
                    ):
                        for j in cutlass.range_constexpr(self.ent_b):
                            e = eb + stid + NSOFT * j
                            if e < e_hi:
                                epr[j] = mPair[ebase + Int64(e)]
                                etr[j] = mT[ebase + Int64(e)]
                                ebr[j] = mB[ebase + Int64(e)]
                        for j in cutlass.range_constexpr(self.ent_b):
                            e = eb + stid + NSOFT * j
                            if e < e_hi:
                                self.scatter(sCP, epr[j], etr[j], ebr[j], nm)
                    cute.arch.barrier(barrier_id=1, number_of_threads=NSOFT)
                    for k in cutlass.range_constexpr(KQ // 4):
                        so = lt * DT_N + 4 * (KQ // 4 * sh + k ^ lsw)
                        cute.make_tensor(lg.iterator + 4 * k, cute.make_layout(4)).store(
                            cute.make_tensor(
                                sCP.iterator + cute.assume(DT_M * DT_N + so, divby=4),
                                cute.make_layout(4),
                            ).load()
                        )
                psa = Float32(0.0)
                psb = Float32(0.0)
                for c2 in cutlass.range_constexpr(KQ // 2):
                    psa, psb = cute.arch.add_packed_f32x2((psa, psb), (lg[2 * c2], lg[2 * c2 + 1]))
                row_sum = row_sum + (psa + psb)
                pp = _split3_ssa(lg.load())
                pbuf = t % 2
                if t > 1:
                    cute.arch.mbarrier_wait(mbar + MB_OF + pbuf, t >> 1 & 1 ^ 1)
                for pc in cutlass.range_constexpr(3):
                    cute.make_tensor(rPs[pc].iterator, cute.make_layout(KQ)).store(pp[pc])
                    cute.copy(st_p_atom, rPs[pc], tPtP[None, sh % 2, None, sh // 2, pc + 3 * pbuf])
                cute.arch.fence_view_async_tmem_store()
                cute.arch.mbarrier_arrive(mbar + MB_PF + pbuf)
                e_lo = n_lo
                e_hi = n_hi
                if t + 1 < total:
                    self.load_ent(mPair, mT, mB, ebase, e_lo, e_hi, stid, epr, etr, ebr)
            if total > 0:
                cute.arch.mbarrier_wait(mbar + MB_OF + (total - 1) % 2, total - 1 >> 1 & 1)
                cute.copy(ld_o_atom, tOtO[None, sh, None, None], rOa)
                cute.arch.fence_view_async_tmem_load()
            sXm[sh * DT_M + lt] = row_sum
            cute.arch.barrier(barrier_id=1, number_of_threads=NSOFT)
            row_sum = sXm[lt] + sXm[DT_M + lt] + (sXm[2 * DT_M + lt] + sXm[3 * DT_M + lt])
            if nsplit > 1:
                pb = (Int64(lin) * Int64(DT_M) + Int64(lt)) * Int64(PW)
                for d4 in cutlass.range_constexpr(DH_ // (4 * NWG)):
                    ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    ov.fill(0.0)
                    if total > 0:
                        ov.store(
                            cute.make_tensor(rOa.iterator + 4 * d4, cute.make_layout(4)).load()
                        )
                    cute.make_tensor(
                        mPart.iterator + cute.assume(pb + Int64(32 * sh + 4 * d4), divby=4),
                        cute.make_layout(4),
                    ).store(ov.load())
                if sh == 0:
                    mPart[pb + Int64(DH_)] = row_sum
            elif i < N:
                ok = row_sum > Float32(0.0)
                inv_l = Float32(0.0)
                lse = Float32(0.0)
                if ok:
                    inv_l = Float32(1.0) / row_sum
                    lse = (m_ref + cute.math.log2(row_sum)) * Float32(LN2)
                o32b = lp64 * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + Int64(32 * sh)
                for d4 in cutlass.range_constexpr(DH_ // (4 * NWG)):
                    ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    ov.fill(0.0)
                    if ok:
                        of = cute.make_tensor(rOa.iterator + 4 * d4, cute.make_layout(4))
                        ov[0], ov[1] = cute.arch.mul_packed_f32x2((of[0], of[1]), (inv_l, inv_l))
                        ov[2], ov[3] = cute.arch.mul_packed_f32x2((of[2], of[3]), (inv_l, inv_l))
                    if Int64(h) < hd0:
                        cute.make_tensor(
                            mO.iterator + cute.assume(o32b + Int64(4 * d4), divby=4),
                            cute.make_layout(4),
                        ).store(ov.load())
                if sh == 0:
                    if Int64(h) < hd0:
                        mLSE[lp64 * l_sP + Int64(h) * l_sH + Int64(i)] = lse
        elif wid < 4 * NWG + 4:
            cute.arch.warpgroup_reg_dealloc(DT_RP)
            bulk = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), bf16)
            ibase = (lp64 * Int64(self.hd) + Int64(h)) * Int64(NB) * Int64(IMG)
            if wid == 4 * NWG:
                self.produce(
                    bulk,
                    mKi,
                    ibase,
                    cute.recast_ptr(sK.iterator),
                    sCb,
                    mbar,
                    MB_KERNEL,
                    MB_KE,
                    DT_KS,
                    total,
                    lane,
                )
            elif wid == 4 * NWG + 1:
                self.produce(
                    bulk,
                    mVi,
                    ibase,
                    cute.recast_ptr(sV.iterator),
                    sCb,
                    mbar,
                    MB_VF,
                    MB_VE,
                    DT_VS,
                    total,
                    lane,
                )
        else:
            cute.arch.warpgroup_reg_dealloc(DT_RM)
            if wid == 4 * NWG + 5:
                for t in cutlass.range(total, unroll=1):
                    ks = t % DT_KS
                    if t == 0:
                        cute.arch.mbarrier_wait(mbar + MB_QF, 0)
                    cute.arch.mbarrier_wait(mbar + MB_KERNEL + ks, t // DT_KS & 1)
                    if t >= 1:
                        cute.arch.mbarrier_wait(mbar + MB_SE, t - 1 & 1)
                    self.issue_qk(tCtS, tCtQ, tCsK, ks)
                    with cute.arch.elect_one():
                        _tc05.commit(mbar + MB_SF)
                        _tc05.commit(mbar + MB_KE + ks)
            elif wid == 4 * NWG + 7:
                for t in cutlass.range(total, unroll=1):
                    vs = t % DT_VS
                    pbuf = t % 2
                    cute.arch.mbarrier_wait(mbar + MB_PF + pbuf, t >> 1 & 1)
                    cute.arch.mbarrier_wait(mbar + MB_VF + vs, t // DT_VS & 1)
                    self.issue_pv(tCtO, tAtP, tCsV, vs, pbuf, t > 0)
                    with cute.arch.elect_one():
                        _tc05.commit(mbar + MB_OF + pbuf)
                        _tc05.commit(mbar + MB_VE + vs)
        cute.arch.barrier()
        if wid == 0:
            cute.arch.dealloc_tmem(tmem_ptr, DT_TMEM)


class _Combine:
    """o / lse of every row from the nsplit slices' partial (O, row sum): one warp per row, 4 dh per lane."""

    def __init__(self, hd):
        self.hd = hd

    @cute.jit
    def __call__(
        self,
        mPart: cute.Tensor,
        mPrm: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        N: Int32,
        P: Int32,
        NL: Int32,
        nsplit: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        l_sP: Int64,
        l_sH: Int64,
        hd0: Int64,
        stream,
    ):
        nrow = NL * P * self.hd * N
        self.kernel(
            mPart, mPrm, mO, mLSE, N, P, nsplit, nrow, o_sP, o_sN, o_sH, l_sP, l_sH, hd0
        ).launch(grid=[(nrow + 7) // 8, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        mPart: cute.Tensor,
        mPrm: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        N: Int32,
        P: Int32,
        nsplit: Int32,
        nrow: Int32,
        o_sP: Int64,
        o_sN: Int64,
        o_sH: Int64,
        l_sP: Int64,
        l_sH: Int64,
        hd0: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        g = bid * 8 + tidx // 32
        dq = tidx % 32
        cute.arch.griddepcontrol_wait()
        if g < nrow:
            i = g % N
            r2 = g // N
            h = r2 % self.hd
            lp = r2 // self.hd
            ly = lp // P
            T = (N + DT_M - 1) // DT_M
            qt = i // DT_M
            lt = i - qt * DT_M
            m2 = mPrm[Int64(ly) * Int64(16) + Int64(7)] * Float32(LOG2E)
            m_ref = Float32(_CM_KNEE + _CM_W) * Float32(LOG2E) + cute.arch.fmax(m2, Float32(0.0))
            acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            acc.fill(0.0)
            lsum = Float32(0.0)
            cbase = ((Int64(lp) * Int64(self.hd) + Int64(h)) * Int64(T) + Int64(qt)) * Int64(nsplit)
            for s_ in cutlass.range(nsplit, unroll=1):
                pb = ((cbase + Int64(s_)) * Int64(DT_M) + Int64(lt)) * Int64(PW)
                v = cute.make_tensor(
                    mPart.iterator + cute.assume(pb + Int64(4 * dq), divby=4), cute.make_layout(4)
                ).load()
                acc.store(acc.load() + v)
                lsum = lsum + mPart[pb + Int64(DH_)]
            ok = lsum > Float32(0.0)
            ov = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            ov.fill(0.0)
            lse = Float32(0.0)
            if ok:
                inv_l = Float32(1.0) / lsum
                for e in cutlass.range_constexpr(4):
                    ov[e] = acc[e] * inv_l
                lse = (m_ref + cute.math.log2(lsum)) * Float32(LN2)
            ob = Int64(lp) * o_sP + Int64(i) * o_sN + Int64(h) * o_sH + Int64(4 * dq)
            if Int64(h) < hd0:
                cute.make_tensor(mO.iterator + cute.assume(ob, divby=4), cute.make_layout(4)).store(
                    ov.load()
                )
                if dq == 0:
                    mLSE[Int64(lp) * l_sP + Int64(h) * l_sH + Int64(i)] = lse


_CACHE = {}


def _fake1d(dtype, align=16):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=align
    )


def _compiled(ent_pf, ent_b, hd):
    key = f"k_{ent_pf}_{ent_b}_{hd}"
    fns = _CACHE.get(key)
    if fns is None:
        f32, i32, i64, bf16 = (Float32, Int32, Int64, cutlass.BFloat16)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        I64 = Int64(1)
        prep = cute.compile(
            _Prep(hd),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(f32),
            _fake1d(i64, 8),
            _fake1d(i32, 4),
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(i32, 4),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            stream,
            options="--enable-tvm-ffi",
        )
        attn = cute.compile(
            _PeriodicTC(ent_pf, ent_b, hd),
            _fake1d(f32),
            _fake1d(bf16),
            _fake1d(bf16),
            _fake1d(f32, 4),
            _fake1d(i32, 4),
            _fake1d(i32, 4),
            _fake1d(i32, 4),
            _fake1d(f32),
            _fake1d(i64, 8),
            _fake1d(i32, 4),
            _fake1d(f32, 4),
            _fake1d(f32, 4),
            _fake1d(f32),
            _fake1d(f32, 4),
            _fake1d(f32),
            Float32(1.0),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            stream,
            options="--enable-tvm-ffi",
        )
        comb = cute.compile(
            _Combine(hd),
            _fake1d(f32),
            _fake1d(f32, 4),
            _fake1d(f32),
            _fake1d(f32, 4),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            I64,
            I64,
            I64,
            I64,
            I64,
            I64,
            stream,
            options="--enable-tvm-ffi",
        )
        fns = (prep, attn, comb)
        _CACHE[key] = fns
    return fns


def _strided_view(t, name):
    st = t.stride()
    q = 16 // t.element_size()
    if st[-1] != 1 or any(x % q != 0 for x in st[:-1]) or t.data_ptr() % 16 != 0 or (min(st) < 0):
        raise ValueError(
            f"{name}: need unit last-dim stride, 16-byte rows and 16-byte alignment, got {st}"
        )
    span = 1 + sum(((n - 1) * x for n, x in zip(t.shape, st)))
    return t.as_strided((span,), (1,))


def _alloc_qkv(lay, nl, p_, n, hd, dev):
    """Persistent 24-head q / k / v storage with the definition's strides (the 12 list heads stay unused)."""
    hp = HL + hd
    if lay != 2:
        return [
            torch.zeros(nl, p_, hp, n, DH_, dtype=torch.float32, device=dev)[:, :, HL:]
            for _ in range(3)
        ]
    w = 3 * hp * DH_
    return [
        torch.zeros(nl, p_, n, w, dtype=torch.float32, device=dev).as_strided(
            (nl, p_, hp, n, DH_), (p_ * n * w, n * w, DH_, w, 1), 0
        )[:, :, HL:]
        for _ in range(3)
    ]


def _check_hd(hd):
    if hd not in HDS:
        raise ValueError(
            f"periodic dense tiles forward (sm100): {hd} dense heads (the kernels compile for {HDS})"
        )


def _nsplit(nl, p_, n, hd, dev):
    """Slices per (head, row tile) live-tile list: the fewest waves of CTAs per unit of work (keyed on shapes only)."""
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    t = (n + DT_M - 1) // DT_M
    c = nl * p_ * hd * t
    smax = max(1, min(4, (n + DT_N - 1) // DT_N // 2))
    best, bcost = (1, None)
    for s_ in range(1, smax + 1):
        cost = -(-c * s_ // nsm) / s_ * (1.0 + 0.15 * (s_ - 1))
        if bcost is None or cost < bcost - 1e-09:
            best, bcost = (s_, cost)
    return best


def _workspace(nl, p_, n, capt, hd, dev, ns=None):
    short_envelope = (n + DT_N - 1) // DT_N
    ns = _nsplit(nl, p_, n, hd, dev) if ns is None else int(ns)
    t = (n + DT_M - 1) // DT_M
    return {
        "nsplit": ns,
        "part": torch.empty(
            nl * p_ * hd * t * ns * DT_M * PW if ns > 1 else 4, dtype=torch.float32, device=dev
        ),
        "kimg": torch.empty(nl * p_ * hd * short_envelope * IMG, dtype=torch.bfloat16, device=dev),
        "vimg": torch.empty(nl * p_ * hd * short_envelope * IMG, dtype=torch.bfloat16, device=dev),
        "flag": torch.empty(nl * p_ * capt, dtype=torch.int32, device=dev),
    }


def setup(context):
    ax = context["axes"]
    nl, p_, n, capt = (int(ax["NL"]), int(ax["P"]), int(ax["N"]), int(ax["CAPT"]))
    hd = int(ax.get("HD", HD))
    _check_hd(hd)
    dev = torch.device(context["device"])
    q, k, v = _alloc_qkv(int(ax["LAY"]), nl, p_, n, hd, dev)
    st = {
        "nl": nl,
        "p": p_,
        "n": n,
        "capt": capt,
        "hd": hd,
        "ws": _workspace(nl, p_, n, capt, hd, dev, ax.get("NSPLIT")),
    }
    return {"state": st, "input_buffers": {"q": q, "k": k, "v": v}}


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
    nl, p_, hd, n, dh = q.shape
    _check_hd(hd)
    if dh != DH_ or int(periodic) != 1 or int(o.shape[3]) > hd:
        raise ValueError(
            f"periodic dense heads: head_dim {dh} (needs {DH_}), periodic {int(periodic)} (needs 1), o heads {int(o.shape[3])} > q heads {hd}"
        )
    if n > MAX_ROWS:
        raise ValueError(
            f"periodic dense tiles forward: N={n} rows exceed the forward's row range ({MAX_ROWS} rows)"
        )
    capt = int(pt_cols.shape[-1])
    cape = int(pt_pair.shape[-1])
    ws = (
        state["ws"]
        if isinstance(state, dict)
        and (state.get("n"), state.get("nl"), state.get("p"), state.get("capt"), state.get("hd"))
        == (n, nl, p_, capt, hd)
        else None
    )
    if ws is None:
        raise ValueError("setup state does not match the call's shape")
    kv = _strided_view(k, "k")
    vv = _strided_view(v, "v")
    ps_ = params.stride()
    prm = params.as_strided(((nl - 1) * ps_[0] + 8,), (1,))
    qs, ks, vs = (q.stride(), k.stride(), v.stride())
    ent_pf, ent_b = (1, 1) if n == 2048 else (8, 4)
    prep, attn, comb = _compiled(ent_pf, ent_b, hd)
    of, lf, ostr = base.out_args(o, lse, nl, p_, n)
    ns = ws["nsplit"]
    prep(
        kv,
        vv,
        pt_lb.view(-1),
        pt_off.view(-1),
        pt_counts.view(-1),
        ws["kimg"],
        ws["vimg"],
        ws["flag"],
        n,
        p_,
        nl,
        capt,
        ks[0],
        ks[1],
        ks[2],
        ks[3],
        vs[0],
        vs[1],
        vs[2],
        vs[3],
    )
    attn(
        _strided_view(q, "q"),
        ws["kimg"],
        ws["vimg"],
        prm,
        ws["flag"],
        pt_rowptr.view(-1),
        pt_cols.view(-1),
        pt_lb.view(-1),
        pt_off.view(-1),
        pt_pair.view(-1),
        pt_t.view(-1),
        pt_b.view(-1),
        of,
        lf,
        ws["part"],
        float(scale),
        n,
        p_,
        nl,
        capt,
        cape,
        ns,
        qs[0],
        qs[1],
        qs[2],
        qs[3],
        *ostr,
    )
    if ns > 1:
        comb(ws["part"], prm, of, lf, n, p_, nl, ns, *ostr)
