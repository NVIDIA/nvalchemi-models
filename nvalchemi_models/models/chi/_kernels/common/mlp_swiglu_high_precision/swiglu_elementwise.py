# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused, twice-differentiable SwiGLU (fwd / bwd / dbl_bwd), fp32 I/O, CuTe DSL -- one kernel launch per entry.

    sigma = 1 / (1 + exp(-a));  s = a sigma;  s' = sigma (1 + a (1 - sigma));  s'' = sigma (1 - sigma) (2 + a (1 - 2 sigma))
    fwd      h    = s u
    bwd      da   = dh u s',                 du  = dh s
    dbl_bwd  g_dh = dda u s' + ddu s,        g_a = dh (dda u s'' + ddu s'),   g_u = dh dda s'

fwd / bwd are this file; the double backward is the sibling ``swiglu_double_backward.py`` (ONE generic kernel for the
halves and gu128 pair layouts; the model passes halves, the wrapper routes fp32 planes to torch).

Every operand is an (M, I) fp32 view with stride(1) == 1, a row stride that is a multiple of 8 elements and a 16-byte
aligned base.  All math is fp32 and each output is stored once in fp32 (nothing is rounded below fp32).
exp(-a) = ex2.approx(-a log2 e), sigma = rcp.approx(1 + exp(-a)), 1 - sigma by subtraction; finite a never yields
NaN / Inf (exp overflow -> sigma = 0, underflow -> sigma = 1).

Kernel: 128-thread CTAs on a 2-D grid, with a 1024-thread backward path for large outputs whose vec4 row width tiles that CTA
exactly; blockIdx.x selects a packet block of a row and blockIdx.y a block of `rpb` rows.
The wide CTAs of a row launch as one thread-block cluster (co-scheduled on a GPC; no cluster features are used inside
the kernel): 2 x 1024-thread backward.  Small and L2-fit calls use row clusters too where whole clusters tile a row:
8 x 256 / 2 x 384-thread CTAs (small fwd / bwd, L2-fit bwd); otherwise small calls with M <= 128 use 256-thread exact-width
CTAs (384 for bwd on narrow rows with M >= 64).
Every thread owns one packet (16 bytes = 4 fp32) of each tensor per row, issues all its loads (L1-bypassing) before any
math, and stores through CuTe copy atoms carrying L2 cache-hint policies:
  * small calls (launch-latency bound): plain loads and stores;
  * while a call's outputs fit in L2: evict-first loads (dead once read) and evict-last stores, so the dirty output
    lines stay resident instead of being written back inside the call;
  * above that: evict-last stores on the bulk of the rows and normal-priority stores plus evict-first loads on the
    rows producing the last 64 MB of output.
Every variant of an (entry, row-width class, offset-width class) is compiled on that class's first call -- never per M.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import swiglu_double_backward as _dbl  # the double backward, a sibling file
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr

BASE_TPB = 128
SMALL_TPB = 256  # exact-width small-call CTAs for M <= SMALL_TPB_MAX_M
SMALL_TPB_MAX_M = 128
SMALL_BWD_TPB = 384  # narrow-row small bwd at SMALL_WIDE_MIN_M <= M <= 128
SMALL_WIDE_MIN_M = 64
CLUSTER = {0: {256: 3}, 1: {1024: 2, 256: 3}}  # big-tier exact-width CTAs per cluster
# Small / L2-fit calls: (CTA threads, CTAs per cluster) shapes used where whole clusters tile a row, first match wins.
SMALL_ROW_CLUSTERS = {0: ((256, 3), (256, 8), (384, 2)), 1: ((256, 3), (256, 8), (384, 2))}
FIT_ROW_CLUSTERS = {0: (), 1: ((256, 8), (384, 2))}
# Big-tier 1024-thread bwd clusters also stack row blocks (cluster y extent up to 8 CTAs in total) when M divides evenly;
# the cluster shape travels as clu = x + CLU_Y * y.
CLU_Y = 100
CLU_PAD = 10000  # added to clu: gridDim.y padded to the cluster's row extent
CLUSTER_MAX = 8
WIDE_TPB = {1: 1024}
WIDE_MIN_OUT = {1: 400 << 20}  # wide CTA crossover by output traffic
WIDE_MIN_BLOCKS = {1: 1}
BIG_FWD_CLUSTER_MIN_VOL = 40 << 20  # amortize a 3x256 row cluster on sufficiently large exact rows
BWD_EXACT_TPB = 768  # exact-width fallback for large I=3072-class rows
BWD_EXACT_MIN_VOL = 50 << 20  # enough packets for a wave-rich large-CTA launch
BWD_EXACT_MIN_BLOCKS = 2
BWD_MID_CLUSTER_MIN_VOL = 32 << 20  # 3x256 cluster crossover below the 768-thread exact-width tier
NEG_LOG2E = -1.4426950408889634
MAX_GRID_Y = 65535

# L2 cache-policy descriptors for the .L2::cache_hint operand (EVICT_NORMAL / EVICT_FIRST / EVICT_LAST).
POL_NORMAL = 0x1000000000000000
POL_FIRST = 0x12F0000000000000
POL_LAST = 0x14F0000000000000

# L2 policy of a load / store: 0 no hint, 1 evict_first, 2 evict_normal, 3 evict_last.  A mode is a pair
# (bulk, tail) = 4 * bulk + tail: rows below the call's tail row use `bulk`, rows at or above it `tail`.
P_NONE, P_EF, P_NORMAL, P_EL = 0, 1, 2, 3
_POL = {P_EF: POL_FIRST, P_NORMAL: POL_NORMAL, P_EL: POL_LAST}

N_IN = {0: 2, 1: 3}
LOAD_ORDER = {0: (0, 1), 1: (1, 2, 0)}  # issue order (fwd [a,u]; bwd [dh,a,u])
N_OUT = {0: 1, 1: 2}
OUT_BYTES = {0: 4, 1: 8}  # bytes written per element
ADDR_GROUPS = {0: (0, 0, 1), 1: (1, 0, 0, 0, 0)}
ADDR_REPS = {0: (0, 2), 1: (1, 0)}

# ---- dispatch -------------------------------------------------------------------------------------------------
SMALL = {0: (16 << 20, 4), 1: (24 << 20, 4)}  # entry -> (total bytes at or below, packet fp32s)
FIT_BYTES = {0: 80 << 20, 1: 112 << 20}  # per-entry output cap for the L2-resident policy pair
TAIL_BYTES = 64 << 20  # above: the tail rows produce the last 64 MB
MODES = {
    "small": (4 * P_NONE + P_NONE, 4 * P_NONE + P_NONE),
    "fit": (4 * P_EF + P_EF, 4 * P_EL + P_EL),
    "big": (4 * P_NORMAL + P_EF, 4 * P_EL + P_NORMAL),
}  # tier -> (load mode, store mode)
MIN_BLOCKS = {0: 0, 1: 0}  # 128-thread fit / big launch bound


# ----------------------------------------------------------------------------------------------- device math
def _silu_terms(a, need_spp: bool):
    """fp32 TensorSSA a -> (sigma, s, s', s'') (s'' None unless need_spp)."""
    e = cute.exp2(a * NEG_LOG2E, fastmath=True)  # exp(-a) = 2^(-a log2 e): one ex2.approx
    sig = cute.rcp(e + 1.0, approx=True, ftz=True)  # sigma
    om = 1.0 - sig  # 1 - sigma
    s = a * sig  # silu
    sp = cute.fma(s, om, sig)  # sigma (1 + a (1 - sigma))
    spp = None
    if need_spp:
        q = cute.fma(a, om - sig, cute.full_like(a, 2.0))  # 2 + a (1 - 2 sigma)
        spp = (sig * om) * q
    return sig, s, sp, spp


def _math(entry: int, x):
    """fp32 packets x (fwd: [a, u]; bwd: [dh, a, u]) -> the entry's fp32 outputs."""
    if entry == 0:
        a, u = x
        _, s, _, _ = _silu_terms(a, False)
        return [s * u]
    if entry == 1:
        dh, a, u = x
        _, s, sp, _ = _silu_terms(a, False)
        return [(dh * u) * sp, dh * s]
    raise ValueError(
        f"entry {entry}: this kernel serves 0 (fwd) and 1 (bwd); the double backward is swiglu_double_backward.py"
    )


# ----------------------------------------------------------------------------------------------- copies
def _ld(t, c, r, hinted: bool, pol, vec: int):
    """`vec` contiguous fp32 of view t at (row r, packet c), L1-bypassing (.cg), optional L2 policy."""
    g = t[(None, c, r)]
    frag = cute.make_rmem_tensor((vec,), Float32)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(),
        Float32,
        num_bits_per_copy=32 * vec,
        load_cache_mode=cute.nvgpu.common.LoadCacheMode.GLOBAL,
    )
    if hinted:
        cute.copy(atom, g, frag, cache_policy=pol)
    else:
        cute.copy(atom, g, frag)
    return frag.load()


def _st(t, c, r, v, hinted: bool, pol, vec: int):
    """Store `vec` fp32 at (row r, packet c), optional L2 policy."""
    g = t[(None, c, r)]
    frag = cute.make_rmem_tensor((vec,), Float32)
    frag.store(v)
    if hinted:
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            Float32,
            num_bits_per_copy=32 * vec,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.GLOBAL,
        )
        cute.copy(atom, frag, g, cache_policy=pol)
    else:
        atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=32 * vec)
        cute.copy(atom, frag, g)


def _ld_off(t, off, hinted: bool, pol, vec: int):
    """Load one packet using a shared, precomputed element offset."""
    off = cute.assume(off, divby=vec)
    g = cute.make_tensor(t.iterator + off, cute.make_layout((vec,), stride=(1,)))
    frag = cute.make_rmem_tensor((vec,), Float32)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyG2ROp(),
        Float32,
        num_bits_per_copy=32 * vec,
        load_cache_mode=cute.nvgpu.common.LoadCacheMode.GLOBAL,
    )
    if hinted:
        cute.copy(atom, g, frag, cache_policy=pol)
    else:
        cute.copy(atom, g, frag)
    return frag.load()


def _st_off(t, off, v, hinted: bool, pol, vec: int):
    """Store one packet using a shared, precomputed element offset."""
    off = cute.assume(off, divby=vec)
    g = cute.make_tensor(t.iterator + off, cute.make_layout((vec,), stride=(1,)))
    frag = cute.make_rmem_tensor((vec,), Float32)
    frag.store(v)
    if hinted:
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            Float32,
            num_bits_per_copy=32 * vec,
            store_cache_mode=cute.nvgpu.common.StoreCacheMode.GLOBAL,
        )
        cute.copy(atom, frag, g, cache_policy=pol)
    else:
        atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=32 * vec)
        cute.copy(atom, frag, g)


# ----------------------------------------------------------------------------------------------- kernel
@cute.kernel
def _kr(
    t0: cute.Tensor,
    t1: cute.Tensor,
    t2: cute.Tensor,
    t3: cute.Tensor,
    t4: cute.Tensor,
    t5: cute.Tensor,
    t6: cute.Tensor,
    t7: cute.Tensor,
    nvec: Int32,
    m: Int32,
    tail_st: Int32,
    tail_ld: Int32,
    entry: cutlass.Constexpr[int],
    pdl: cutlass.Constexpr[bool],
    ld_mode: cutlass.Constexpr[int],
    st_mode: cutlass.Constexpr[int],
    rpb: cutlass.Constexpr[int],
    vec: cutlass.Constexpr[int],
    tpb: cutlass.Constexpr[int],
    full: cutlass.Constexpr[bool],
    stride_pattern: cutlass.Constexpr[int],
    padded: cutlass.Constexpr[bool],
):
    """One packet of each tensor per thread per row; CTA tile = tpb packets x rpb rows.  t0..: the entry's inputs
    then outputs as (vec, I/vec, M) packet views (trailing slots unused).  Rows >= tail_ld / tail_st take the tail
    side of a row-switching load / store mode."""
    ts = [t0, t1, t2, t3, t4, t5, t6, t7]
    nin = N_IN[entry]
    nout = N_OUT[entry]
    tin = ts[:nin]
    tout = ts[nin : nin + nout]
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    if cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()  # before the first global access
    v = bidx * tpb + tidx  # packet (column group) of the row
    if cutlass.const_expr(full):
        c = v  # exact width: every packet lies in the row
    else:
        c = cutlass.min(v, nvec - 1)  # loads clamped into the row; stores predicated on v < nvec
    r0 = bidy * rpb
    rs = []
    xs = []
    packet_offs = []
    for j in cutlass.range_constexpr(rpb):
        if cutlass.const_expr(rpb == 1 and not padded):
            r = bidy  # gridDim.y == M: always a valid row
        elif cutlass.const_expr(rpb == 1):
            r = cutlass.min(bidy, m - 1)  # gridDim.y padded to the cluster's row extent
        else:
            r = cutlass.min(r0 + j, m - 1)
        rs.append(r)
        lpol = Int64(_POL.get(ld_mode // 4, 0))
        if cutlass.const_expr(ld_mode // 4 != ld_mode % 4):
            if r >= tail_ld:
                lpol = Int64(_POL[ld_mode % 4])
        if cutlass.const_expr(stride_pattern == 1):
            offs = (r * ts[0].layout.stride[2] + c * vec,)
        elif cutlass.const_expr(stride_pattern == 2):
            reps = ADDR_REPS[entry]
            offs = (
                r * ts[reps[0]].layout.stride[2] + c * vec,
                r * ts[reps[1]].layout.stride[2] + c * vec,
            )
        else:
            offs = ()
        packet_offs.append(offs)
        x = [None] * nin
        for k in cutlass.range_constexpr(nin):  # gate / up first: the sigmoid chain starts first
            kk = LOAD_ORDER[entry][k]
            if cutlass.const_expr(stride_pattern == 0):
                x[kk] = _ld(tin[kk], c, r, ld_mode != 0, lpol, vec)
            else:
                grp = 0 if stride_pattern == 1 else ADDR_GROUPS[entry][kk]
                x[kk] = _ld_off(tin[kk], offs[grp], ld_mode != 0, lpol, vec)
        xs.append(x)
    for j in cutlass.range_constexpr(rpb):  # every load issued above; compute, store
        spol = Int64(_POL.get(st_mode // 4, 0))
        if cutlass.const_expr(st_mode // 4 != st_mode % 4):
            if rs[j] >= tail_st:
                spol = Int64(_POL[st_mode % 4])
        if cutlass.const_expr(full and rpb == 1 and padded):
            ok = bidy < m
        elif cutlass.const_expr(full and rpb == 1):
            ok = True
        elif cutlass.const_expr(full):
            ok = r0 + j < m
        elif cutlass.const_expr(rpb == 1):
            ok = v < nvec
        else:
            ok = (v < nvec) and (r0 + j < m)
        if ok:
            y = _math(entry, xs[j])
            for o in cutlass.range_constexpr(nout):
                if cutlass.const_expr(stride_pattern == 0):
                    _st(tout[o], c, rs[j], y[o], st_mode != 0, spol, vec)
                else:
                    go = 0 if stride_pattern == 1 else ADDR_GROUPS[entry][nin + o]
                    _st_off(tout[o], packet_offs[j][go], y[o], st_mode != 0, spol, vec)


def _view(p, nvec, m, ld, vec: int, wide: bool):
    """(vec, I/vec, M) : (1, vec, ld) view of an (M, I) row-strided buffer: t[(None, c, r)] = vec contiguous fp32.
    wide: 64-bit row stride (offsets may reach 2^31), else 32-bit."""
    ldv = cute.assume(ld if wide else Int32(ld), divby=vec)
    return cute.make_tensor(p, cute.make_layout((vec, nvec, m), stride=(1, vec, ldv)))


def _launch(
    entry: int,
    ptrs,
    lds,
    nvec,
    m,
    tail_st,
    tail_ld,
    stream,
    pdl,
    stride_pattern,
    ld_mode,
    st_mode,
    rpb,
    vec,
    tpb,
    wide,
    full,
    minb,
    clu,
):
    if cutlass.const_expr(stride_pattern == 1):
        lds = [lds[0]] * len(lds)
    elif cutlass.const_expr(stride_pattern == 2):
        if cutlass.const_expr(entry == 0):
            lds = [lds[0], lds[0], lds[2]]
        else:
            lds = [lds[0], lds[1], lds[1], lds[1], lds[1]]
    ts = [_view(p, nvec, m, ld, vec, wide) for p, ld in zip(ptrs, lds)]
    ts = ts + [ts[0]] * (8 - len(ts))
    kw = {"min_blocks_per_mp": minb} if minb else {}
    if cutlass.const_expr(
        clu > 1 and not NO_CLUSTER
    ):  # co-schedule the CTAs of a row block (clu = x + CLU_Y * y)
        kw["cluster"] = (clu % CLU_Y, max(1, (clu % CLU_PAD) // CLU_Y), 1)
    cy = (clu % CLU_PAD) // CLU_Y
    if cutlass.const_expr(
        clu >= CLU_PAD
    ):  # row-stacked cluster: pad gridDim.y to a multiple of its row extent
        _kr(
            *ts,
            nvec,
            m,
            tail_st,
            tail_ld,
            entry,
            pdl,
            ld_mode,
            st_mode,
            rpb,
            vec,
            tpb,
            full,
            stride_pattern,
            True,
        ).launch(
            grid=(cute.ceil_div(nvec, tpb), cute.ceil_div(m, cy) * cy, 1),
            block=(tpb, 1, 1),
            stream=stream,
            use_pdl=pdl,
            **kw,
        )
    else:
        _kr(
            *ts,
            nvec,
            m,
            tail_st,
            tail_ld,
            entry,
            pdl,
            ld_mode,
            st_mode,
            rpb,
            vec,
            tpb,
            full,
            stride_pattern,
            False,
        ).launch(
            grid=(cute.ceil_div(nvec, tpb), cute.ceil_div(m, rpb), 1),
            block=(tpb, 1, 1),
            stream=stream,
            use_pdl=pdl,
            **kw,
        )


@cute.jit
def _h_fwd(
    pa: cute.Pointer,
    pu: cute.Pointer,
    ph: cute.Pointer,
    nvec: Int32,
    m: Int32,
    tail_st: Int32,
    tail_ld: Int32,
    lda: Int64,
    ldu: Int64,
    ldh: Int64,
    stream: cuda.CUstream,
    pdl: cutlass.Constexpr[bool],
    ld_mode: cutlass.Constexpr[int],
    st_mode: cutlass.Constexpr[int],
    stride_pattern: cutlass.Constexpr[int],
    rpb: cutlass.Constexpr[int],
    vec: cutlass.Constexpr[int],
    tpb: cutlass.Constexpr[int],
    wide: cutlass.Constexpr[bool],
    full: cutlass.Constexpr[bool],
    minb: cutlass.Constexpr[int],
    clu: cutlass.Constexpr[int],
):
    _launch(
        0,
        [pa, pu, ph],
        [lda, ldu, ldh],
        nvec,
        m,
        tail_st,
        tail_ld,
        stream,
        pdl,
        stride_pattern,
        ld_mode,
        st_mode,
        rpb,
        vec,
        tpb,
        wide,
        full,
        minb,
        clu,
    )


@cute.jit
def _h_bwd(
    pdh: cute.Pointer,
    pa: cute.Pointer,
    pu: cute.Pointer,
    pda: cute.Pointer,
    pdu: cute.Pointer,
    nvec: Int32,
    m: Int32,
    tail_st: Int32,
    tail_ld: Int32,
    lddh: Int64,
    lda: Int64,
    ldu: Int64,
    ldda: Int64,
    lddu: Int64,
    stream: cuda.CUstream,
    pdl: cutlass.Constexpr[bool],
    ld_mode: cutlass.Constexpr[int],
    st_mode: cutlass.Constexpr[int],
    stride_pattern: cutlass.Constexpr[int],
    rpb: cutlass.Constexpr[int],
    vec: cutlass.Constexpr[int],
    tpb: cutlass.Constexpr[int],
    wide: cutlass.Constexpr[bool],
    full: cutlass.Constexpr[bool],
    minb: cutlass.Constexpr[int],
    clu: cutlass.Constexpr[int],
):
    _launch(
        1,
        [pdh, pa, pu, pda, pdu],
        [lddh, lda, ldu, ldda, lddu],
        nvec,
        m,
        tail_st,
        tail_ld,
        stream,
        pdl,
        stride_pattern,
        ld_mode,
        st_mode,
        rpb,
        vec,
        tpb,
        wide,
        full,
        minb,
        clu,
    )


_HOSTS = {0: _h_fwd, 1: _h_bwd}


# ----------------------------------------------------------------------------------------------- Python glue
_COMPILED: dict = {}  # variant key -> compiled host function (code only)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _check(*ts):
    m, i = ts[0].shape
    for t in ts:
        assert t.dim() == 2 and t.shape[0] == m and t.shape[1] == i, (  # noqa: S101
            "all operands must be (M, I) views"
        )
        assert t.dtype == torch.float32, "fp32 operands only"  # noqa: S101
        assert t.stride(1) == 1 and t.stride(0) % 8 == 0 and t.stride(0) >= i, (  # noqa: S101
            "row stride: multiple of 8 elements"
        )
        assert t.data_ptr() % 16 == 0, "16-byte alignment required"  # noqa: S101
    assert i % 128 == 0 and 1 <= m <= 2 * MAX_GRID_Y  # noqa: S101
    return m, i


def _fake(entry: int):
    n = N_IN[entry] + N_OUT[entry]
    return tuple(
        [make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16)] * n
        + [Int32(1)] * 4
        + [Int64(1)] * n
        + [cuda.CUstream(0)]
    )


def _tier(entry: int, m: int, i: int):
    """(tier, vec, rpb) of a call."""
    vol = m * i
    lim, svec = SMALL[entry]
    if (4 * N_IN[entry] + OUT_BYTES[entry]) * vol <= lim and m <= MAX_GRID_Y:
        return "small", svec, 1
    rpb = 1 if m <= MAX_GRID_Y else 2
    if entry == 0 and m <= MAX_GRID_Y:
        pair_limit = (60 << 20) if i <= 4096 else (68 << 20)
        if (24 << 20) < vol <= pair_limit:
            rpb = 2
    tier = "fit" if OUT_BYTES[entry] * vol <= FIT_BYTES[entry] else "big"
    return tier, 4, rpb


def _row_cluster(entry: int, tier: str, vec: int, i: int):
    """(tpb, cluster size) of the first small / fit row-cluster shape whose clusters tile a row, else None."""
    shapes = SMALL_ROW_CLUSTERS[entry] if tier == "small" else FIT_ROW_CLUSTERS[entry]
    for tpb, clu in shapes:
        if (i // vec) % (tpb * clu) == 0:
            return tpb, clu
    return None


def _variant(entry: int, tier: str, vec: int, rpb: int, i: int, tpb: int):
    ld_mode, st_mode = MODES[tier]
    minb = (
        0
        if tier == "small"
        else (
            WIDE_MIN_BLOCKS[entry]
            if entry in WIDE_TPB and tpb == WIDE_TPB[entry]
            else BWD_EXACT_MIN_BLOCKS
            if entry == 1 and tpb == BWD_EXACT_TPB
            else MIN_BLOCKS[entry]
        )
    )
    full = (i // vec) % tpb == 0
    if tier == "big":
        clu = CLUSTER.get(entry, {}).get(tpb, 1) if full else 1
        while (i // vec // tpb) % clu:  # largest power-of-two cluster dividing the row's CTA count
            clu //= 2
    else:
        rc = _row_cluster(entry, tier, vec, i)
        clu = rc[1] if rc and rc[0] == tpb else 1
    return ld_mode, st_mode, rpb, vec, tpb, full, minb, clu


def _class_variants(entry: int, i: int):
    """Every variant an (entry, row-width class) may launch: the small tier, the fit / big tiers at 1 row per CTA
    and at 2 (M > 65535)."""
    svec = SMALL[entry][1]
    out = [_variant(entry, "small", svec, 1, i, BASE_TPB)]
    rc = _row_cluster(entry, "small", svec, i)
    for t in (SMALL_TPB, SMALL_BWD_TPB if entry == 1 else 0, rc[0] if rc else 0):
        if t and (i // svec) % t == 0:
            out.append(_variant(entry, "small", svec, 1, i, t))  # noqa: PERF401
    for tier in ("fit", "big"):
        big = tier == "big"
        for rpb in (1, 2):
            out.append(_variant(entry, tier, 4, rpb, i, BASE_TPB))
            rc = _row_cluster(entry, "fit", 4, i) if not big else None
            if rc:
                out.append(_variant(entry, tier, 4, rpb, i, rc[0]))
            if entry in WIDE_TPB and big and (i // 4) % WIDE_TPB[entry] == 0:
                out.append(_variant(entry, tier, 4, rpb, i, WIDE_TPB[entry]))
            if entry == 0 and big and (i // 4) % (256 * 3) == 0:
                out.append(_variant(entry, tier, 4, rpb, i, 256))
            if entry == 1 and big and (i // 4) % BWD_EXACT_TPB == 0:
                out.append(_variant(entry, tier, 4, rpb, i, BWD_EXACT_TPB))
            if entry == 1 and big and (i // 4) % (256 * 3) == 0:
                out.append(_variant(entry, tier, 4, rpb, i, 256))
    for vv in list(out):
        if _stack_rows(entry, vv):
            y = 2
            while vv[7] * y <= CLUSTER_MAX:
                out.append(vv[:7] + (vv[7] + CLU_Y * y,))
                y *= 2
            y = CLUSTER_MAX // vv[7]
            out.append(vv[:7] + (vv[7] + CLU_Y * y + CLU_PAD,))
    return out


def _stack_rows(entry: int, vv) -> bool:
    """Whether a big-tier variant (1 row per CTA, exact width) may stack row blocks into its cluster."""
    return (
        (vv[0], vv[1]) == MODES["big"]
        and vv[2] == 1
        and vv[5]
        and 1 < vv[7] < CLU_Y
        and entry == 1
        and (vv[4] == WIDE_TPB[1] or (vv[4] == 256 and vv[7] == 3))
    )


def _stride_pattern(entry: int, tensors):
    """0 arbitrary strides; 1 one shared stride; 2 the two stride groups produced by paired buffers."""
    lds = tuple(t.stride(0) for t in tensors)
    if all(ld == lds[0] for ld in lds[1:]):
        return 1
    group0 = {0: (0, 1), 1: (1, 2, 3, 4)}[entry]
    group1 = {0: (2,), 1: (0,)}[entry]
    if all(lds[k] == lds[group0[0]] for k in group0[1:]) and all(
        lds[k] == lds[group1[0]] for k in group1[1:]
    ):
        return 2
    return 0


# Per-arch launch switches (Ampere, cc < 9): no thread-block clusters (the kernels use none of their features: a cluster only
# co-schedules a row's CTAs, so dropping it gives the same bits) and no PDL. Both False on Hopper / Blackwell (unchanged trace).
# A hardware constant, fixed at import (the registry loads the bundle on first use, on the device it runs on).
NO_CLUSTER = NO_PDL = bool(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9)


def _dispatch(entry: int, pdl: bool, tensors, m: int, i: int):
    """Launch the entry on (M, I) views `tensors` (inputs first, then outputs)."""
    pdl = pdl and not NO_PDL
    tier, vec, rpb = _tier(entry, m, i)
    wide_cta = (
        vec == 4
        and entry in WIDE_TPB
        and tier == "big"
        and OUT_BYTES[entry] * m * i >= WIDE_MIN_OUT[entry]
        and (i // vec) % WIDE_TPB[entry] == 0
    )
    exact_bwd_cta = (
        entry == 1
        and tier == "big"
        and not wide_cta
        and m * i > BWD_EXACT_MIN_VOL
        and (i // vec) % BWD_EXACT_TPB == 0
    )
    mid_bwd_cta = (
        entry == 1
        and tier == "big"
        and not wide_cta
        and not exact_bwd_cta
        and m * i > BWD_MID_CLUSTER_MIN_VOL
        and (i // vec) % (256 * 3) == 0
    )
    big_fwd_cluster = (
        entry == 0
        and tier == "big"
        and m * i > BIG_FWD_CLUSTER_MIN_VOL
        and (i // vec) % (256 * 3) == 0
    )
    tpb = (
        256
        if big_fwd_cluster
        else WIDE_TPB[entry]
        if wide_cta
        else BWD_EXACT_TPB
        if exact_bwd_cta
        else 256
        if mid_bwd_cta
        else BASE_TPB
    )
    rc = _row_cluster(entry, tier, vec, i) if tier != "big" else None
    if rc:
        tpb = rc[0]
    elif tier == "small" and m <= SMALL_TPB_MAX_M:
        narrow = SMALL_BWD_TPB if entry == 1 else 0
        if narrow and i <= 4096 and m >= SMALL_WIDE_MIN_M and (i // vec) % narrow == 0:
            tpb = narrow
        elif (i // vec) % SMALL_TPB == 0 and (entry != 0 or i <= 4096):
            tpb = SMALL_TPB
    var = _variant(entry, tier, vec, rpb, i, tpb)
    if _stack_rows(entry, var):
        y = 1
        while var[7] * y * 2 <= CLUSTER_MAX and m % (y * 2) == 0:
            y *= 2
        max_y = CLUSTER_MAX // var[7]
        if y < max_y:
            y = max_y
            var = var[:7] + (var[7] + CLU_Y * y + CLU_PAD,)
        elif y > 1:
            var = var[:7] + (var[7] + CLU_Y * y,)
    wide = max((m - 1) * t.stride(0) + i for t in tensors) >= (1 << 31)
    stride_pattern = _stride_pattern(entry, tensors)
    key = (entry, pdl, wide, stride_pattern, NO_CLUSTER) + var
    fn = _COMPILED.get(key)
    if fn is None:  # first call of this class: compile every variant it may use
        for vv in _class_variants(entry, i):
            k = (entry, pdl, wide, stride_pattern, NO_CLUSTER) + vv
            if k not in _COMPILED:
                _COMPILED[k] = cute.compile(
                    _HOSTS[entry],
                    *_fake(entry),
                    pdl,
                    vv[0],
                    vv[1],
                    stride_pattern,
                    vv[2],
                    vv[3],
                    vv[4],
                    wide,
                    vv[5],
                    vv[6],
                    vv[7],
                )
        fn = _COMPILED[key]
    per_row = OUT_BYTES[entry] * i
    tail = max(0, m - TAIL_BYTES // per_row) if tier == "big" else 0
    fn(
        *[
            make_ptr(Float32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for t in tensors
        ],
        Int32(i // vec),
        Int32(m),
        Int32(tail),
        Int32(tail),
        *[Int64(t.stride(0)) for t in tensors],
        _stream(),
    )


def run_fwd(a, u, h, *, pdl=False):
    """h = silu(a) u."""
    m, i = _check(a, u, h)
    _dispatch(0, bool(pdl), (a, u, h), m, i)


def run_bwd(dh, a, u, da, du, *, pdl=False):
    """da = dh u silu'(a), du = dh silu(a)."""
    m, i = _check(dh, a, u, da, du)
    _dispatch(1, bool(pdl), (dh, a, u, da, du), m, i)


def run_dbl_bwd(dda, ddu, dh, a, u, g_dh, g_a, g_u, *, pdl=False):
    """g_dh = dda u s' + ddu s;  g_a = dh (dda u s'' + ddu s');  g_u = dh dda s'.

    ONE generic kernel (``swiglu_double_backward.py``) for every pair layout. The (a, u), (dda, ddu) and (g_a, g_u) pairs must sit in the
    same layout: one shared row stride and one shared element offset between the two halves of a pair (halves: ``2 I`` and
    ``I``); ``dh`` / ``g_dh`` are row-contiguous (M, I)."""
    del pdl
    m, i = _check(dda, ddu, dh, a, u, g_dh, g_a, g_u)
    s = a.stride(0)
    d = u.data_ptr() - a.data_ptr()
    pairs = ((a, u), (dda, ddu), (g_a, g_u))
    if (
        d % 4
        or any(
            x.stride(0) != s or y.stride(0) != s or y.data_ptr() - x.data_ptr() != d
            for x, y in pairs
        )
        or dh.stride(0) != i
        or g_dh.stride(0) != i
    ):
        raise ValueError(
            "swiglu dbl_bwd: the (a, u), (dda, ddu) and (g_a, g_u) pairs need one shared row stride and half offset "
            "and dh / g_dh must be row-contiguous (the wrapper makes the operands canonical)"
        )
    if m * max(s, i) + abs(d // 4) >= 1 << 31:
        raise ValueError(
            f"swiglu dbl_bwd: element offsets of M={m}, I={i} exceed int32 (the wrapper chunks the rows)"
        )
    _dbl.launch(a, dh, dda, g_dh, g_a, m, i, s, 0, d // 4)


def _pair(x: torch.Tensor, i: int):
    """The two (M, I) views of an (M, 2I) halves buffer: X[:, :I] | X[:, I:]."""
    return x[:, :i], x[:, i:]


def run(gu, dh, ddgu, gen_code, entry, layout, y, ygu):
    """Generic entry: 0 fwd -> y = h; 1 bwd -> ygu = [da | du]; 2 dbl_bwd -> y = g_dh, ygu = [g_a | g_u]."""
    i = gu.shape[1] // 2
    e = int(entry)
    if int(layout) not in (0, 2) or (int(layout) == 2 and e != 2):
        raise ValueError(f"layout {layout} (0 halves; 2 gu128 for entry 2 only)")
    a, u = _pair(gu, i)
    if e == 0:
        run_fwd(a, u, y)
    elif e == 1:
        da, du = _pair(ygu, i)
        run_bwd(dh, a, u, da, du)
    elif e == 2:
        _dbl.run(gu, dh, ddgu, gen_code, entry, layout, y, ygu)  # layouts 0 halves / 2 gu128
    else:
        raise ValueError(f"entry {entry} not in 0..2")
