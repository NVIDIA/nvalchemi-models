# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused, twice-differentiable SwiGLU (fwd / bwd / dbl_bwd) in CuTe DSL -- one kernel launch per entry.

    sigma = 1 / (1 + exp(-a));  s = a sigma;  s' = sigma (1 + a (1 - sigma));  s'' = sigma (1 - sigma) (2 + a (1 - 2 sigma))
    fwd      h    = s u
    bwd      da   = dh u s',                 du  = dh s
    dbl_bwd  g_dh = dda u s' + ddu s,        g_a = dh (dda u s'' + ddu s'),   g_u = dh dda s'

Every operand is an (M, I) bf16 view with stride(1) == 1 and a row stride that is a multiple of 8 elements (16 B).
All math is fp32; each output is rounded once (RNE).  exp(-a) = ex2.approx(-a log2 e), sigma = rcp.approx(1 + exp(-a)),
1 - sigma by subtraction (contract-approved); finite a never yields NaN / Inf (exp overflow -> sigma = 0, underflow ->
sigma = 1).

Kernel: 128-thread CTAs on a 2-D grid (blockIdx.x = block of 128 packets of a row, blockIdx.y = block of RPB rows;
the largest derivative calls use 512-thread bwd / 256-thread dbl CTAs with a blocks-per-SM launch bound);
every thread owns one packet (16 bytes = 8 bf16; 8 bytes on small latency-bound calls) of each tensor per row.  No
in-kernel division; I % 128 == 0 so a packet never straddles a row.  Loads and stores are 128-bit CuTe copy atoms
carrying an L2 cache-hint policy (the public `cache_policy` operand of `cute.copy` on CopyG2ROp / CopyR2GOp):
  * while a call's outputs fit in L2: evict-first input loads (dead once read) and evict-last output stores, so the
    dirty output lines stay resident and are never written back inside the call;
  * above that: evict-last stores on the bulk of the rows and normal-priority stores plus evict-first loads on the
    rows producing the last 64 MB (96 MB at >= 256 MB) of output, so the resident set settles before the tail;
  * small 8-byte-packet calls: plain loads and stores (they are launch-latency bound).
Variants are compiled per (entry, packet width, rows per thread, policy mode, stride class) on the entry's first
call -- never per M.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr

TPB = 128  # threads per CTA
VEC = 8  # elements per 16-byte packet
NEG_LOG2E = -1.4426950408889634
MAX_GRID_Y = 65535

# L2 cache-policy descriptors for the .L2::cache_hint operand (the createpolicy values CUTLASS uses for its
# CacheHintSm90 / Sm100 EVICT_NORMAL / EVICT_FIRST / EVICT_LAST).
POL_NORMAL = 0x1000000000000000
POL_FIRST = 0x12F0000000000000
POL_LAST = 0x14F0000000000000

# load modes:  0 plain, 1 ld.global.cs, 2 L2 evict_first, 3 evict_first on rows >= tail_ld (normal before)
# store modes: 0 plain, 1 L2 evict_last, 3 evict_last on rows >= tail_st (normal before), 5 (evict_first before),
#              7 evict_last on rows < tail_st and normal priority on the tail rows
LD_PLAIN, LD_CS, LD_EF, LD_TAIL_EF = 0, 1, 2, 3
LD_L1 = "cg"  # L1 side of the loads: None (default .ca), "cg" (L2 only), "ef" / "na" (L1 evict-first / no-allocate)
ST_PLAIN, ST_EL, ST_TAIL_EL_NORMAL, ST_TAIL_EL_EF, ST_BULK_EL_TAIL_NORMAL = 0, 1, 3, 5, 7

N_IN = {0: 2, 1: 3, 2: 5}
LOAD_ORDER = {
    0: (0, 1),
    1: (1, 2, 0),
    2: (3, 4, 0, 1, 2),
}  # input index issue order (fwd [a,u]; bwd [dh,a,u]; dbl [dda,ddu,dh,a,u])
N_OUT = {0: 1, 1: 2, 2: 3}
OUT_BYTES = {0: 2, 1: 4, 2: 6}  # bytes written per element

# ---- dispatch knobs -------------------------------------------------------------------------------------------
CFG = dict(
    tiny_elems={
        0: 256 << 10,
        1: 256 << 10,
        2: 256 << 10,
    },  # 4-byte packets (VEC2) at or below (M * I elements) ...
    tiny_max_i=4096,  # ... for narrow rows only (wide rows lose with VEC2)
    small_elems={
        0: 256 << 10,
        1: 512 << 10,
        2: 7 << 20,
    },  # 8-byte packets (VEC4) at or below (M * I elements)
    small_elems_narrow={1: 2 << 20},  # ... and for I <= 4096 (bwd)
    small_ld=LD_PLAIN,
    small_st=ST_PLAIN,
    fit_bytes={
        0: 80 << 20,
        1: 80 << 20,
        2: 80 << 20,
    },  # outputs at or below: the L2-resident policy pair
    fit_ld=LD_EF,
    fit_st=ST_EL,
    fit_tail_st=64 << 20,
    fit_tail_ld=64 << 20,  # (tails: row-switching modes only)
    big_ld=LD_TAIL_EF,
    big_st=ST_BULK_EL_TAIL_NORMAL,
    big_tail_st=64 << 20,
    big_tail_ld=64 << 20,  # above fit_bytes ...
    big_tail_switch_bytes=256 << 20,
    big_tail_st_large=64 << 20,
    big_tail_ld_large=64 << 20,
    fwd_r4=(50 << 20, 150 << 20),  # fwd: 4 rows per thread inside this volume band ...
    fwd_r2=32 << 20,
    fwd_r2_rows=2,  # ... fwd_r2_rows per thread above this volume
    fwd_r4_rows=4,  # rows per thread inside the fwd_r4 band
    min_blocks={(2, 8, 1): 10},  # (entry, vec, rpb) -> min CTAs/SM (dbl 16-byte: 51-reg budget)
    smem_carveout=None,  # preferred L1/shared split (None = default; 0 measured neutral)
    full_max_elems={
        0: 17 << 20,
        1: 17 << 20,
        2: 0,
    },  # exact-width 16-byte kernels only up to this volume
    wide_cta={
        0: (TPB, 0, 0),
        1: (512, 3, 100 << 20),
        2: (256, 4, 100 << 20),
    },  # entry -> (threads, min CTAs/SM, min elements)
)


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
    """fp32 packets x (fwd: [a, u]; bwd: [dh, a, u]; dbl: [dda, ddu, dh, a, u]) -> the entry's fp32 outputs."""
    if entry == 0:
        a, u = x
        _, s, _, _ = _silu_terms(a, False)
        return [s * u]
    if entry == 1:
        dh, a, u = x
        _, s, sp, _ = _silu_terms(a, False)
        return [(dh * u) * sp, dh * s]
    dda, ddu, dh, a, u = x
    _, s, sp, spp = _silu_terms(a, True)
    dda_u = dda * u
    g_dh = cute.fma(dda_u, sp, ddu * s)
    g_a = dh * cute.fma(dda_u, spp, ddu * sp)
    g_u = (dh * dda) * sp
    return [g_dh, g_a, g_u]


# ----------------------------------------------------------------------------------------------- copies
def _l1_attrs():
    """Extra L1-side attributes of the directional load atoms (LD_L1 knob)."""
    if LD_L1 == "cg":
        return {"load_cache_mode": cute.nvgpu.common.LoadCacheMode.GLOBAL}
    if LD_L1 == "ef":
        return {"l1c_evict_priority": cute.nvgpu.common.CacheEvictionPriority.EVICT_FIRST}
    if LD_L1 == "na":
        return {"l1c_evict_priority": cute.nvgpu.common.CacheEvictionPriority.NO_ALLOCATE}
    return {}


def _ld(t, c, r, mode: int, vec: int, pol):
    """`vec` contiguous bf16 of view t at (row r, packet c) as a bf16 vector, loaded per `mode` (pol: L2 policy,
    mode 2).  The fp32 conversion is done by the caller after every load has been issued."""
    g = t[(None, c, r)]
    if mode == LD_PLAIN and LD_L1 is None:
        return g.load()
    frag = cute.make_rmem_tensor((vec,), BFloat16)
    if mode == LD_PLAIN:
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(), BFloat16, num_bits_per_copy=16 * vec, **_l1_attrs()
        )
        cute.copy(atom, g, frag)
    elif mode == LD_CS:
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=16 * vec,
            load_cache_mode=cute.nvgpu.common.LoadCacheMode.STREAMING,
        )
        cute.copy(atom, g, frag)
    else:
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(), BFloat16, num_bits_per_copy=16 * vec, **_l1_attrs()
        )
        cute.copy(atom, g, frag, cache_policy=pol)
    return frag.load()


def _st(t, c, r, v, mode: int, vec: int, pol):
    """Store `vec` fp32 as bf16 (one RNE rounding) per `mode` (pol: L2 policy, modes >= 1)."""
    g = t[(None, c, r)]
    if mode == ST_PLAIN:
        g.store(v.to(BFloat16))
    else:
        frag = cute.make_rmem_tensor((vec,), BFloat16)
        frag.store(v.to(BFloat16))
        atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=16 * vec)
        cute.copy(atom, frag, g, cache_policy=pol)


# ----------------------------------------------------------------------------------------------- kernel
@cute.kernel
def _kr_fwd(
    t0: cute.Tensor,
    t1: cute.Tensor,
    t2: cute.Tensor,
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
    full: cutlass.Constexpr[bool],
    tpb: cutlass.Constexpr[int],
):
    """One packet of each tensor per thread per row; wide 1-row CTA tiles (gridDim.x = packets per row / 128,
    gridDim.y = ceil(M / rpb)).  t0..: the entry's inputs then outputs as (vec, I/vec, M) packet views.  Store modes
    3 / 5 switch to evict_last at row tail_st; load mode 3 switches to evict_first at row tail_ld (the rows whose
    outputs end the call resident in L2 must not be displaced)."""
    ts = [t0, t1, t2]
    nin = N_IN[entry]
    nout = N_OUT[entry]
    tin = ts[:nin]
    tout = ts[nin : nin + nout]
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    if cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()
    v = bidx * tpb + tidx  # packet (column group) of the row
    if cutlass.const_expr(full):
        c = v  # exact width: every packet lies in the row
    else:
        c = cutlass.min(v, nvec - 1)  # loads clamped into the row; stores predicated on v < nvec
    r0 = bidy * rpb
    rs = []
    xs = []
    for j in cutlass.range_constexpr(rpb):
        if cutlass.const_expr(rpb == 1):
            r = bidy  # gridDim.y == M: always a valid row
        else:
            r = cutlass.min(r0 + j, m - 1)
        rs.append(r)
        lpol = Int64(POL_FIRST)
        if cutlass.const_expr(ld_mode == LD_TAIL_EF):
            if r < tail_ld:
                lpol = Int64(POL_NORMAL)
        x = [None] * nin
        for k in cutlass.range_constexpr(nin):  # first-use order: gate / up first (the sigmoid
            kk = LOAD_ORDER[entry][k]  # chain starts as soon as they land), dh last
            x[kk] = _ld(tin[kk], c, r, ld_mode, vec, lpol)
        xs.append(x)
    for j in cutlass.range_constexpr(rpb):  # every load issued above; convert, compute, store
        y = _math(entry, [xx.to(Float32) for xx in xs[j]])
        spol = Int64(POL_LAST)
        if cutlass.const_expr(st_mode == ST_TAIL_EL_NORMAL):
            if rs[j] < tail_st:
                spol = Int64(POL_NORMAL)
        if cutlass.const_expr(st_mode == ST_TAIL_EL_EF):
            if rs[j] < tail_st:
                spol = Int64(POL_FIRST)
        if cutlass.const_expr(st_mode == ST_BULK_EL_TAIL_NORMAL):
            if rs[j] >= tail_st:
                spol = Int64(POL_NORMAL)
        if cutlass.const_expr(full and rpb == 1):
            ok = True
        elif cutlass.const_expr(full):
            ok = r0 + j < m
        elif cutlass.const_expr(rpb == 1):
            ok = v < nvec
        else:
            ok = (v < nvec) and (r0 + j < m)
        if ok:
            for o in cutlass.range_constexpr(nout):
                _st(tout[o], c, rs[j], y[o], st_mode, vec, spol)


@cute.kernel
def _kr_bwd(
    t0: cute.Tensor,
    t1: cute.Tensor,
    t2: cute.Tensor,
    t3: cute.Tensor,
    t4: cute.Tensor,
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
    full: cutlass.Constexpr[bool],
    tpb: cutlass.Constexpr[int],
):
    """One packet of each tensor per thread per row; wide 1-row CTA tiles (gridDim.x = packets per row / 128,
    gridDim.y = ceil(M / rpb)).  t0..: the entry's inputs then outputs as (vec, I/vec, M) packet views.  Store modes
    3 / 5 switch to evict_last at row tail_st; load mode 3 switches to evict_first at row tail_ld (the rows whose
    outputs end the call resident in L2 must not be displaced)."""
    ts = [t0, t1, t2, t3, t4]
    nin = N_IN[entry]
    nout = N_OUT[entry]
    tin = ts[:nin]
    tout = ts[nin : nin + nout]
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    if cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()
    v = bidx * tpb + tidx  # packet (column group) of the row
    if cutlass.const_expr(full):
        c = v  # exact width: every packet lies in the row
    else:
        c = cutlass.min(v, nvec - 1)  # loads clamped into the row; stores predicated on v < nvec
    r0 = bidy * rpb
    rs = []
    xs = []
    for j in cutlass.range_constexpr(rpb):
        if cutlass.const_expr(rpb == 1):
            r = bidy  # gridDim.y == M: always a valid row
        else:
            r = cutlass.min(r0 + j, m - 1)
        rs.append(r)
        lpol = Int64(POL_FIRST)
        if cutlass.const_expr(ld_mode == LD_TAIL_EF):
            if r < tail_ld:
                lpol = Int64(POL_NORMAL)
        x = [None] * nin
        for k in cutlass.range_constexpr(nin):  # first-use order: gate / up first (the sigmoid
            kk = LOAD_ORDER[entry][k]  # chain starts as soon as they land), dh last
            x[kk] = _ld(tin[kk], c, r, ld_mode, vec, lpol)
        xs.append(x)
    for j in cutlass.range_constexpr(rpb):  # every load issued above; convert, compute, store
        y = _math(entry, [xx.to(Float32) for xx in xs[j]])
        spol = Int64(POL_LAST)
        if cutlass.const_expr(st_mode == ST_TAIL_EL_NORMAL):
            if rs[j] < tail_st:
                spol = Int64(POL_NORMAL)
        if cutlass.const_expr(st_mode == ST_TAIL_EL_EF):
            if rs[j] < tail_st:
                spol = Int64(POL_FIRST)
        if cutlass.const_expr(st_mode == ST_BULK_EL_TAIL_NORMAL):
            if rs[j] >= tail_st:
                spol = Int64(POL_NORMAL)
        if cutlass.const_expr(full and rpb == 1):
            ok = True
        elif cutlass.const_expr(full):
            ok = r0 + j < m
        elif cutlass.const_expr(rpb == 1):
            ok = v < nvec
        else:
            ok = (v < nvec) and (r0 + j < m)
        if ok:
            for o in cutlass.range_constexpr(nout):
                _st(tout[o], c, rs[j], y[o], st_mode, vec, spol)


@cute.kernel
def _kr_dbl(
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
    full: cutlass.Constexpr[bool],
    tpb: cutlass.Constexpr[int],
):
    """One packet of each tensor per thread per row; wide 1-row CTA tiles (gridDim.x = packets per row / 128,
    gridDim.y = ceil(M / rpb)).  t0..: the entry's inputs then outputs as (vec, I/vec, M) packet views.  Store modes
    3 / 5 switch to evict_last at row tail_st; load mode 3 switches to evict_first at row tail_ld (the rows whose
    outputs end the call resident in L2 must not be displaced)."""
    ts = [t0, t1, t2, t3, t4, t5, t6, t7]
    nin = N_IN[entry]
    nout = N_OUT[entry]
    tin = ts[:nin]
    tout = ts[nin : nin + nout]
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    if cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()
    v = bidx * tpb + tidx  # packet (column group) of the row
    if cutlass.const_expr(full):
        c = v  # exact width: every packet lies in the row
    else:
        c = cutlass.min(v, nvec - 1)  # loads clamped into the row; stores predicated on v < nvec
    r0 = bidy * rpb
    rs = []
    xs = []
    for j in cutlass.range_constexpr(rpb):
        if cutlass.const_expr(rpb == 1):
            r = bidy  # gridDim.y == M: always a valid row
        else:
            r = cutlass.min(r0 + j, m - 1)
        rs.append(r)
        lpol = Int64(POL_FIRST)
        if cutlass.const_expr(ld_mode == LD_TAIL_EF):
            if r < tail_ld:
                lpol = Int64(POL_NORMAL)
        x = [None] * nin
        for k in cutlass.range_constexpr(nin):  # first-use order: gate / up first (the sigmoid
            kk = LOAD_ORDER[entry][k]  # chain starts as soon as they land), dh last
            x[kk] = _ld(tin[kk], c, r, ld_mode, vec, lpol)
        xs.append(x)
    for j in cutlass.range_constexpr(rpb):  # every load issued above; convert, compute, store
        y = _math(entry, [xx.to(Float32) for xx in xs[j]])
        spol = Int64(POL_LAST)
        if cutlass.const_expr(st_mode == ST_TAIL_EL_NORMAL):
            if rs[j] < tail_st:
                spol = Int64(POL_NORMAL)
        if cutlass.const_expr(st_mode == ST_TAIL_EL_EF):
            if rs[j] < tail_st:
                spol = Int64(POL_FIRST)
        if cutlass.const_expr(st_mode == ST_BULK_EL_TAIL_NORMAL):
            if rs[j] >= tail_st:
                spol = Int64(POL_NORMAL)
        if cutlass.const_expr(full and rpb == 1):
            ok = True
        elif cutlass.const_expr(full):
            ok = r0 + j < m
        elif cutlass.const_expr(rpb == 1):
            ok = v < nvec
        else:
            ok = (v < nvec) and (r0 + j < m)
        if ok:
            for o in cutlass.range_constexpr(nout):
                _st(tout[o], c, rs[j], y[o], st_mode, vec, spol)


_KR = {0: _kr_fwd, 1: _kr_bwd, 2: _kr_dbl}


def _view(p, nvec, m, ld, vec: int, wide: bool):
    """(vec, I/vec, M) : (1, vec, ld) view of an (M, I) row-strided buffer: t[(None, c, r)] = vec contiguous bf16.
    wide: 64-bit row stride (offsets may reach 2^31), else 32-bit."""
    ld8 = cute.assume(ld if wide else Int32(ld), divby=VEC)
    return cute.make_tensor(p, cute.make_layout((vec, nvec, m), stride=(1, vec, ld8)))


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
    ld_mode,
    st_mode,
    rpb,
    vec,
    wide,
    full,
    tpb,
):
    ts = [_view(p, nvec, m, ld, vec, wide) for p, ld in zip(ptrs, lds)]
    minb = CFG["min_blocks"].get(
        (entry, vec, rpb), 0
    )  # register cap = 65536 / (minb * tpb); 0 = default
    if tpb != TPB:
        minb = CFG["wide_cta"][entry][1]
    kw = {"min_blocks_per_mp": minb} if minb else {}
    if CFG["smem_carveout"] is not None:  # no shared memory is used: prefer the max-L1 split
        kw["preferred_smem_carveout"] = CFG["smem_carveout"]
    _KR[entry](
        *ts, nvec, m, tail_st, tail_ld, entry, pdl, ld_mode, st_mode, rpb, vec, full, tpb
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
    rpb: cutlass.Constexpr[int],
    vec: cutlass.Constexpr[int],
    wide: cutlass.Constexpr[bool],
    full: cutlass.Constexpr[bool],
    tpb: cutlass.Constexpr[int],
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
        ld_mode,
        st_mode,
        rpb,
        vec,
        wide,
        full,
        tpb,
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
    rpb: cutlass.Constexpr[int],
    vec: cutlass.Constexpr[int],
    wide: cutlass.Constexpr[bool],
    full: cutlass.Constexpr[bool],
    tpb: cutlass.Constexpr[int],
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
        ld_mode,
        st_mode,
        rpb,
        vec,
        wide,
        full,
        tpb,
    )


@cute.jit
def _h_dbl(
    pdda: cute.Pointer,
    pddu: cute.Pointer,
    pdh: cute.Pointer,
    pa: cute.Pointer,
    pu: cute.Pointer,
    pgdh: cute.Pointer,
    pga: cute.Pointer,
    pgu: cute.Pointer,
    nvec: Int32,
    m: Int32,
    tail_st: Int32,
    tail_ld: Int32,
    lddda: Int64,
    ldddu: Int64,
    lddh: Int64,
    lda: Int64,
    ldu: Int64,
    ldgdh: Int64,
    ldga: Int64,
    ldgu: Int64,
    stream: cuda.CUstream,
    pdl: cutlass.Constexpr[bool],
    ld_mode: cutlass.Constexpr[int],
    st_mode: cutlass.Constexpr[int],
    rpb: cutlass.Constexpr[int],
    vec: cutlass.Constexpr[int],
    wide: cutlass.Constexpr[bool],
    full: cutlass.Constexpr[bool],
    tpb: cutlass.Constexpr[int],
):
    _launch(
        2,
        [pdda, pddu, pdh, pa, pu, pgdh, pga, pgu],
        [lddda, ldddu, lddh, lda, ldu, ldgdh, ldga, ldgu],
        nvec,
        m,
        tail_st,
        tail_ld,
        stream,
        pdl,
        ld_mode,
        st_mode,
        rpb,
        vec,
        wide,
        full,
        tpb,
    )


_HOSTS = {0: _h_fwd, 1: _h_bwd, 2: _h_dbl}


# ----------------------------------------------------------------------------------------------- Python glue
_COMPILED: dict = {}  # (entry, pdl, ld_mode, st_mode, rpb, vec, wide) -> compiled host function (code only)


def _ptr(t: torch.Tensor):
    return make_ptr(BFloat16, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _check(*ts):
    m, i = ts[0].shape
    for t in ts:
        assert t.dim() == 2 and t.shape[0] == m and t.shape[1] == i, (  # noqa: S101
            "all operands must be (M, I) views"
        )
        assert t.dtype == torch.bfloat16, "bf16 operands only"  # noqa: S101
        assert t.stride(1) == 1 and t.stride(0) % VEC == 0 and t.stride(0) >= i, (  # noqa: S101
            "row stride must be a multiple of 8"
        )
        assert t.data_ptr() % 16 == 0, "16-byte alignment required"  # noqa: S101
    assert i % 128 == 0 and 1 <= m <= 4 * MAX_GRID_Y  # noqa: S101
    return m, i


def _fake(entry: int):
    n = N_IN[entry] + N_OUT[entry]
    return tuple(
        [make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16)] * n
        + [Int32(1)] * 4
        + [Int64(1)] * n
        + [cuda.CUstream(0)]
    )


def _variants(entry: int):
    """Every (ld_mode, st_mode, rpb, vec) an entry may use (the stride class is compiled lazily)."""
    out = [
        (CFG["small_ld"], CFG["small_st"], 1, 4, TPB),
        (CFG["small_ld"], CFG["small_st"], 1, 2, TPB),
    ]
    if entry in (0, 1):
        out.append((CFG["small_ld"], CFG["small_st"], 1, 1, TPB))
    rows = (1, 2, 3, 4) if entry == 0 else (1, 2)
    for r in rows:
        out.append((CFG["fit_ld"], CFG["fit_st"], r, VEC, TPB))
        out.append((CFG["big_ld"], CFG["big_st"], r, VEC, TPB))
    wt = CFG["wide_cta"][entry][0]
    if wt != TPB:  # wide CTAs: both policy pairs, so any threshold works
        out.append((CFG["big_ld"], CFG["big_st"], 1, VEC, wt))
        out.append((CFG["fit_ld"], CFG["fit_st"], 1, VEC, wt))
    return out


def _get(
    entry: int,
    pdl: bool,
    ld_mode: int,
    st_mode: int,
    rpb: int,
    vec: int,
    wide: bool,
    full: bool,
    tpb: int,
):
    """Compiled variant; every variant of the (entry, stride class, width class) is compiled on its first use --
    never per M."""
    key = (entry, pdl, ld_mode, st_mode, rpb, vec, wide, full, tpb)
    fn = _COMPILED.get(key)
    if fn is None:
        for l, s, r, vv, t in _variants(entry):  # noqa: E741
            k = (entry, pdl, l, s, r, vv, wide, full, t)
            if k not in _COMPILED:
                _COMPILED[k] = cute.compile(
                    _HOSTS[entry], *_fake(entry), pdl, l, s, r, vv, wide, full, t
                )
        fn = _COMPILED[key]
    return fn


def _plan(entry: int, m: int, i: int):
    """(ld_mode, st_mode, rpb, vec, tail_st, tail_ld) of a call: the tail rows are the ones producing the last
    tail bytes of output (only used by the row-switching policy modes)."""
    vol = m * i
    out_bytes = OUT_BYTES[entry] * vol
    per_row = OUT_BYTES[entry] * i
    tiny_vec = 1 if entry in (0, 1) and i <= 3072 else 2
    if (
        vol <= CFG["tiny_elems"][entry]
        and i <= CFG["tiny_max_i"]
        and i % (TPB * tiny_vec) == 0
        and m <= MAX_GRID_Y
    ):
        return CFG["small_ld"], CFG["small_st"], 1, tiny_vec, 0, 0
    small = vol <= CFG["small_elems"][entry] or (
        i <= 4096 and vol <= CFG["small_elems_narrow"].get(entry, 0)
    )
    if small and i % (TPB * 4) == 0 and m <= MAX_GRID_Y:
        return CFG["small_ld"], CFG["small_st"], 1, 4, 0, 0
    if entry == 0:
        lo, hi = CFG["fwd_r4"]
        rpb = (
            CFG["fwd_r4_rows"]
            if lo < vol <= hi
            else (CFG["fwd_r2_rows"] if (vol > CFG["fwd_r2"] or m > MAX_GRID_Y) else 1)
        )
    else:
        rpb = 2 if m > MAX_GRID_Y else 1
    if out_bytes <= CFG["fit_bytes"][entry]:
        return (
            CFG["fit_ld"],
            CFG["fit_st"],
            rpb,
            VEC,
            max(0, m - CFG["fit_tail_st"] // per_row),
            max(0, m - CFG["fit_tail_ld"] // per_row),
        )
    big = out_bytes >= CFG["big_tail_switch_bytes"]
    tail_st = CFG["big_tail_st_large"] if big else CFG["big_tail_st"]
    tail_ld = CFG["big_tail_ld_large"] if big else CFG["big_tail_ld"]
    return (
        CFG["big_ld"],
        CFG["big_st"],
        rpb,
        VEC,
        max(0, m - tail_st // per_row),
        max(0, m - tail_ld // per_row),
    )


def _dispatch(entry: int, pdl: bool, tensors, m: int, i: int):
    """Launch the entry on (M, I) views `tensors` (inputs first, then outputs)."""
    ld_mode, st_mode, rpb, vec, tail_st, tail_ld = _plan(entry, m, i)
    wide = max((m - 1) * t.stride(0) + i for t in tensors) >= (1 << 31)
    # exact-width predicate-free kernel: small-packet tiers and latency-bound 16-byte calls only (the memory-bound
    # 16-byte dbl kernels keep the predicate)
    tpb = TPB
    wt, _, wmin = CFG["wide_cta"][entry]
    if (
        wt != TPB
        and vec == VEC
        and rpb == 1
        and m * i > wmin
        and (i // VEC) % wt == 0
        and m * i > CFG["full_max_elems"][entry]
    ):
        tpb = wt  # wide launch-bounded CTAs for the largest calls
    full = (i // vec) % tpb == 0 and (vec < VEC or m * i <= CFG["full_max_elems"][entry])
    fn = _get(entry, pdl, ld_mode, st_mode, rpb, vec, wide, full, tpb)
    fn(
        *[_ptr(t) for t in tensors],
        Int32(i // vec),
        Int32(m),
        Int32(tail_st),
        Int32(tail_ld),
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
    """g_dh = dda u s' + ddu s;  g_a = dh (dda u s'' + ddu s');  g_u = dh dda s'."""
    m, i = _check(dda, ddu, dh, a, u, g_dh, g_a, g_u)
    _dispatch(2, bool(pdl), (dda, ddu, dh, a, u, g_dh, g_a, g_u), m, i)


def _pair(x: torch.Tensor, layout: int, i: int):
    """The two (M, I) views of an (M, 2I) buffer: 0 halves X[:, :I] | X[:, I:], 1 planes X.view(2, M, I)[0] | [1]."""
    if int(layout) == 0:
        return x[:, :i], x[:, i:]
    v = x.view(2, x.shape[0], i)
    return v[0], v[1]


def run(gu, dh, ddgu, gen_code, entry, layout, y, ygu):
    """Generic entry: 0 fwd -> y = h; 1 bwd -> ygu = [da | du]; 2 dbl_bwd -> y = g_dh, ygu = [g_a | g_u]."""
    i = gu.shape[1] // 2
    a, u = _pair(gu, layout, i)
    e = int(entry)
    if e == 0:
        run_fwd(a, u, y)
    elif e == 1:
        da, du = _pair(ygu, layout, i)
        run_bwd(dh, a, u, da, du)
    elif e == 2:
        dda, ddu = _pair(ddgu, layout, i)
        g_a, g_u = _pair(ygu, layout, i)
        run_dbl_bwd(dda, ddu, dh, a, u, y, g_a, g_u)
    else:
        raise ValueError(f"entry {entry} not in 0..2")
