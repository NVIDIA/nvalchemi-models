# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# fp32 hidden RMSNorm (hidden kind), CuTe DSL.
#
# Per row of D fp32 (r = rsqrt(mean x^2 + eps), xh = x r, u = g dy):
#   1 fwd        y = g xh, rstd = r
#   2 bwd_force  dx  = r (u - xh c),                  c = mean(u xh)
#   3 bwd_outer  dxo = r (g dyo - xh mean(g dyo xh)),  dgo = sum_rows dyo xh
#
# This file serves entries 1 and 3 (entry 2 is served by force_backward_rows / small_rows_backward).
#
# Row kernels: WPR warps own one row (thread tr of the row owns the float4 columns (v * 32 WPR + tr) * 4), RPC rows per
# CTA, the row held in registers; every row sum is a per-thread fixed-order sum, a warp butterfly and (WPR > 1) a fixed
# order smem combine behind one CTA barrier. r is recomputed from x in every entry (rstd_in is not read).
# Entry 1: one CTA per RPC rows. Entry 3 (gain gradient): zero_prefetch's one-CTA kernel zeroes dg (and prefetches the first rows
# into L2), then a persistent kernel (PDL) streams its rows through a per-thread cp.async smem ring, writes the row
# outputs, accumulates its column partials in registers, and after griddepcontrol_wait adds them (row slots summed in
# smem first) to dg with fp32 vector atomics.
import cutlass
import cutlass.cute as cute
import torch
import zero_prefetch
from arch_gate import NO_CLUSTER, NO_PDL, atomic_add_vec, gdc_wait  # noqa: F401
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000

VEC = 4  # fp32 per 16-byte vector
ALIGN = 16
FMAX = 16  # register-resident floats per thread per row tensor
FMAX_RING = (
    16  # ring kernels: fp32 per thread per row tensor (smem per thread bounds the CTAs per SM)
)


def _cfg(D, fmax=FMAX):
    """(warps per row, rows per CTA) for row width D (a multiple of 128): at most fmax fp32 per thread per tensor."""
    k = D // 128
    wpr = next(w for w in range(1, k + 1) if k % w == 0 and 4 * k // w <= fmax)
    rpc = max(1, 8 // wpr)
    return wpr, rpc


def _bfly(vals):
    for o in (16, 8, 4, 2, 1):
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=o) for v in vals]
    return vals


def _ldh(src, dst):
    """Global 16-byte row fragment -> registers, L2 evict-first (read once)."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), Float32, num_bits_per_copy=128)
    cute.copy(atom, src, dst, cache_policy=Int64(_EVICT_FIRST))


def _sth(src, dst):
    """Registers -> global 16-byte row output fragment, L2 evict-last."""
    atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Float32, num_bits_per_copy=128)
    cute.copy(atom, src, dst, cache_policy=Int64(_EVICT_LAST))


def _tile(t, idx):
    return cute.local_tile(t, (VEC,), (idx,))


# ------------------------------------------------------------------------------------------------------------- fwd
def _build_fwd(D, RPC_OV=None):
    WPR, RPC = _cfg(D)
    RPC = RPC if RPC_OV is None else RPC_OV
    TPR = 32 * WPR
    THREADS = TPR * RPC
    NV = D // (VEC * TPR)
    F = NV * VEC
    SMEM = RPC * WPR * 4 + 64

    @cute.kernel
    def kernel(
        mX: cute.Tensor, mG: cute.Tensor, mY: cute.Tensor, mR: cute.Tensor, M: Int32, eps: Float32
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        slot = warp // WPR
        wr = warp % WPR
        tr = tidx % TPR
        smem = cutlass.utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout(RPC * WPR), byte_alignment=16)
        row = bidx * RPC + slot
        rowc = cutlass.min(row, M - 1)
        xr = cute.make_rmem_tensor(cute.make_layout(F), Float32)
        gr = cute.make_rmem_tensor(cute.make_layout(F), Float32)
        xrow = mX[rowc, None]
        for v in cutlass.range_constexpr(NV):
            _ldh(_tile(xrow, v * TPR + tr), _tile(xr, v))
        for v in cutlass.range_constexpr(NV):
            cute.autovec_copy(_tile(mG, v * TPR + tr), _tile(gr, v))
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        for i in cutlass.range_constexpr(0, F, 2):
            s0 = s0 + xr[i] * xr[i]
            s1 = s1 + xr[i + 1] * xr[i + 1]
        ss = _bfly([s0 + s1])[0]
        if const_expr(WPR > 1):
            if lane == 0:
                sRed[slot * WPR + wr] = ss
            cute.arch.sync_threads()
            ss = sRed[slot * WPR]
            for w in cutlass.range_constexpr(1, WPR):
                ss = ss + sRed[slot * WPR + w]
        r = cute.math.rsqrt(ss / Float32(D) + eps)
        if row < M:
            yrow = mY[row, None]
            for v in cutlass.range_constexpr(NV):
                o = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
                for j in cutlass.range_constexpr(VEC):
                    o[j] = (xr[v * VEC + j] * r) * gr[v * VEC + j]
                _sth(o, _tile(yrow, v * TPR + tr))
            if tr == 0:
                mR[row] = r

    @cute.jit
    def host(
        mX: cute.Tensor,
        mG: cute.Tensor,
        mY: cute.Tensor,
        mR: cute.Tensor,
        M: Int32,
        eps: Float32,
        stream,
    ):
        kernel(mX, mG, mY, mR, M, eps).launch(
            grid=[cute.ceil_div(M, RPC), 1, 1], block=[THREADS, 1, 1], smem=SMEM, stream=stream
        )

    return host


@cute.jit
def _combine_slots(
    acc: cute.Tensor,
    sDg: cute.Tensor,
    slot: Int32,
    tr: Int32,
    RPC: cutlass.Constexpr[int],
    TPR: cutlass.Constexpr[int],
    NV: cutlass.Constexpr[int],
):
    """Sum the CTA's RPC row slots' column partials (fixed order) into sDg[0, :] (visible after a barrier)."""
    srow = sDg[slot, None]
    if const_expr(RPC > 1):
        if slot > 0:
            for v in cutlass.range_constexpr(NV):
                cute.autovec_copy(_tile(acc, v), _tile(srow, v * TPR + tr))
        cute.arch.sync_threads()
        if slot == 0:
            t = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
            for s in cutlass.range_constexpr(1, RPC):
                orow = sDg[s, None]
                for v in cutlass.range_constexpr(NV):
                    cute.autovec_copy(_tile(orow, v * TPR + tr), t)
                    for j in cutlass.range_constexpr(VEC):
                        acc[v * VEC + j] = acc[v * VEC + j] + t[j]
            for v in cutlass.range_constexpr(NV):
                cute.autovec_copy(_tile(acc, v), _tile(srow, v * TPR + tr))
    else:
        for v in cutlass.range_constexpr(NV):
            cute.autovec_copy(_tile(acc, v), _tile(srow, v * TPR + tr))


# --------------------------------------------------------------------------- gain-gradient kernel (entry 3)
RING_BYTES = 216 * 1024  # smem per SM for the cp.async rings


def _ring_cfg(stage_bytes):
    """(stages, CTAs per SM) of a cp.async ring with stage_bytes per stage: the deepest ring that still leaves two
    CTAs per SM, else the deepest that fits one."""
    for need in (2, 1):
        for s in (4, 3, 2):
            cps = RING_BYTES // (s * stage_bytes + 2048)
            if cps >= need:
                return s, min(cps, 4)
    return 2, 1


@cute.jit
def _issue(
    sRing: cute.Tensor,
    mT0: cute.Tensor,
    mT1: cute.Tensor,
    it: Int32,
    bidx: Int32,
    gdim: Int32,
    ngroups: Int32,
    M: Int32,
    slot: Int32,
    tr: Int32,
    tidx: Int32,
    T: cutlass.Constexpr[int],
    S: cutlass.Constexpr[int],
    NV: cutlass.Constexpr[int],
    TPR: cutlass.Constexpr[int],
    THREADS: cutlass.Constexpr[int],
    RPC: cutlass.Constexpr[int],
):
    """cp.async this thread's float4s of row group bidx + it * gdim (tensors mT0, mT1) into ring stage it % S,
    then commit a group (an empty one past the CTA's last group)."""
    atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=128)
    grp = bidx + it * gdim
    if grp < ngroups:
        rowc = cutlass.min(grp * RPC + slot, M - 1)
        st = it % S
        r0 = mT0[rowc, None]
        r1 = mT1[rowc, None]
        for v in cutlass.range_constexpr(NV):
            cute.copy(
                atom,
                _tile(r0, v * TPR + tr),
                _tile(sRing, ((st * T + 0) * NV + v) * THREADS + tidx),
            )
            cute.copy(
                atom,
                _tile(r1, v * TPR + tr),
                _tile(sRing, ((st * T + 1) * NV + v) * THREADS + tidx),
            )
    cute.arch.cp_async_commit_group()


def _build_dgk(D, RPC_OV=None):
    """Persistent gain-gradient kernel of entry 3 (x, dyo -> dxo + dgo partials). Each thread streams its own float4s
    of the CTA's row groups through an S-stage cp.async ring in smem (no cross-thread smem traffic for the data), sums
    from the ring, then re-reads the ring for the outputs; the column partials stay in registers. Launched with PDL
    behind zero_prefetch's kernel (which zeroes mDg): every output row is written first, then griddepcontrol_wait, then the
    CTA's column partials (its row slots summed in a fixed order) are added to mDg with fp32 vector atomics."""
    WPR, RPC = _cfg(D, FMAX_RING)
    RPC = RPC if RPC_OV is None else RPC_OV
    TPR = 32 * WPR
    THREADS = TPR * RPC
    NV = D // (VEC * TPR)
    F = NV * VEC
    T = 2
    NRED = 2
    RED = RPC * NRED * WPR
    STAGE = T * NV * THREADS * VEC  # floats
    S, CPS = _ring_cfg(STAGE * 4)
    RING = max(S * STAGE, RPC * D)  # the ring is reused as the slot-combine buffer at the end
    SMEM = RING * 4 + 2 * RED * 4 + 256

    @cute.kernel
    def kernel(
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDy: cute.Tensor,
        mA: cute.Tensor,
        mDdg: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mDg: cute.Tensor,
        M: Int32,
        eps: Float32,
    ):
        # PDL secondary of zero_prefetch's kernel: reads only caller inputs, writes its row outputs (untouched by earlier
        # kernels); mDg (which zero_prefetch's kernel writes) is only touched after griddepcontrol_wait below
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp = tidx // 32
        lane = tidx % 32
        slot = warp // WPR
        wr = warp % WPR
        tr = tidx % TPR
        smem = cutlass.utils.SmemAllocator()
        sRing = smem.allocate_tensor(Float32, cute.make_layout(RING), byte_alignment=16)
        sRed = smem.allocate_tensor(Float32, cute.make_layout(2 * RED), byte_alignment=16)
        gr = cute.make_rmem_tensor(cute.make_layout(F), Float32)
        acc = cute.make_rmem_tensor(cute.make_layout(F), Float32)
        acc.fill(0.0)
        for v in cutlass.range_constexpr(NV):
            cute.autovec_copy(_tile(mG, v * TPR + tr), _tile(gr, v))
        ngroups = (M + (RPC - 1)) // RPC
        nit = (ngroups - bidx + (gdim - 1)) // gdim
        for k in cutlass.range_constexpr(S - 1):
            _issue(
                sRing,
                mX,
                mDy,
                Int32(k),
                bidx,
                gdim,
                ngroups,
                M,
                slot,
                tr,
                tidx,
                T,
                S,
                NV,
                TPR,
                THREADS,
                RPC,
            )
        xr = cute.make_rmem_tensor(cute.make_layout(F), Float32)
        dr = cute.make_rmem_tensor(cute.make_layout(F), Float32)
        for it in cutlass.range(0, nit):
            _issue(
                sRing,
                mX,
                mDy,
                it + (S - 1),
                bidx,
                gdim,
                ngroups,
                M,
                slot,
                tr,
                tidx,
                T,
                S,
                NV,
                TPR,
                THREADS,
                RPC,
            )
            cute.arch.cp_async_wait_group(S - 1)
            st = it % S
            par = it % 2
            row = (bidx + it * gdim) * RPC + slot
            s0 = Float32(0.0)  # sum x^2
            s1 = Float32(0.0)  # sum g dy x
            for v in cutlass.range_constexpr(NV):
                cute.autovec_copy(
                    _tile(sRing, ((st * T + 0) * NV + v) * THREADS + tidx), _tile(xr, v)
                )
                cute.autovec_copy(
                    _tile(sRing, ((st * T + 1) * NV + v) * THREADS + tidx), _tile(dr, v)
                )
            for i in cutlass.range_constexpr(F):
                u = gr[i] * dr[i]
                s0 = s0 + xr[i] * xr[i]
                s1 = s1 + u * xr[i]
            s0, s1 = _bfly([s0, s1])
            if const_expr(WPR > 1):
                base = (par * RPC + slot) * (NRED * WPR)
                if lane == 0:
                    sRed[base + wr] = s0
                    sRed[base + WPR + wr] = s1
                if const_expr(RPC > 1):
                    # the row slots never share data inside the loop: each syncs only its own WPR warps
                    cute.arch.barrier(barrier_id=1 + slot, number_of_threads=TPR)
                else:
                    cute.arch.sync_threads()
                s0 = sRed[base]
                s1 = sRed[base + WPR]
                for w in cutlass.range_constexpr(1, WPR):
                    s0 = s0 + sRed[base + w]
                    s1 = s1 + sRed[base + WPR + w]
            r = cute.math.rsqrt(s0 / Float32(D) + eps)
            c = r * (s1 / Float32(D))
            r2 = r * r
            # bwd: dxo = (r g) dyo - (r^2 c) x;  dgo += dyo (x r)
            c2 = r2 * c
            if row < M:
                o1row = mO1[row, None]
                for v in cutlass.range_constexpr(NV):
                    o1 = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
                    for j in cutlass.range_constexpr(VEC):
                        i = v * VEC + j
                        o1[j] = (r * gr[i]) * dr[i] - c2 * xr[i]
                        acc[i] = acc[i] + dr[i] * (xr[i] * r)
                    _sth(o1, _tile(o1row, v * TPR + tr))
        cute.arch.sync_threads()  # every thread is done with the ring before it becomes the slot-combine buffer
        sDg = cute.make_tensor(sRing.iterator, cute.make_layout((RPC, D), stride=(D, 1)))
        _combine_slots(acc, sDg, slot, tr, RPC, TPR, NV)  # slot 0's acc = the CTA's column partials
        gdc_wait()  # zero_prefetch's zeros of mDg are complete and visible
        if slot == 0:
            for v in cutlass.range_constexpr(NV):
                t = cute.make_rmem_tensor(cute.make_layout(VEC), Float32)
                for j in cutlass.range_constexpr(VEC):
                    t[j] = acc[v * VEC + j]
                atomic_add_vec(_tile(mDg, v * TPR + tr).iterator, t)

    @cute.jit
    def host(
        mX: cute.Tensor,
        mG: cute.Tensor,
        mDy: cute.Tensor,
        mA: cute.Tensor,
        mDdg: cute.Tensor,
        mO1: cute.Tensor,
        mO2: cute.Tensor,
        mDg: cute.Tensor,
        M: Int32,
        eps: Float32,
        P: Int32,
        stream,
    ):
        kernel(mX, mG, mDy, mA, mDdg, mO1, mO2, mDg, M, eps).launch(
            grid=[P, 1, 1],
            block=[THREADS, 1, 1],
            smem=SMEM,
            stream=stream,
            use_pdl=(True and not NO_PDL),
        )

    return host, RPC, CPS


# ------------------------------------------------------------------------------------------------------- host side
_CACHE = {}
_SMS = {}


def _rows(D, m):
    return make_fake_tensor(Float32, (m, D), stride=(D, 1), assumed_align=ALIGN)


def _vec(D):
    return make_fake_tensor(Float32, (D,), stride=(1,), assumed_align=ALIGN)


def _stream():
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def _fwd_fn(D, rpc=None):
    key = ("fwd", D, rpc)
    fn = _CACHE.get(key)
    if fn is None:
        m = cute.sym_int()
        rs = make_fake_tensor(Float32, (m,), stride=(1,), assumed_align=4)
        fn = cute.compile(
            _build_fwd(D, rpc),
            _rows(D, m),
            _vec(D),
            _rows(D, m),
            rs,
            Int32(1),
            Float32(1e-6),
            _stream(),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    return fn


def _dgk_fn(D, rpc=None):
    key = ("dgk", D, rpc)
    ent = _CACHE.get(key)
    if ent is None:
        host, rpc_, cps = _build_dgk(D, rpc)
        m = cute.sym_int()
        fn = cute.compile(
            host,
            _rows(D, m),
            _vec(D),
            _rows(D, m),
            _rows(D, m),
            _vec(D),
            _rows(D, m),
            _rows(D, m),
            _vec(D),
            Int32(1),
            Float32(1e-6),
            Int32(1),
            _stream(),
            options="--enable-tvm-ffi",
        )
        ent = _CACHE[key] = (fn, rpc_, cps)
    return ent


GAIN_MIN_CTAS = 64


def _small_rpc(D, M, fmax, target):
    """Rows per CTA for M rows: the default, halved (down to 1) while the grid would have fewer than target CTAs
    (small M is latency-bound: more, smaller CTAs)."""
    _, rpc = _cfg(D, fmax)
    while rpc > 1 and (M + rpc - 1) // rpc < target:
        rpc //= 2
    return rpc


def _gain_entry(dev, M, D, eps, x, g, d, a, q, o1, o2, dg):
    """Entry 3: zero_prefetch's kernel (dg = 0, L2 prefetch of the first rows), then the persistent row kernel (PDL) adding its
    CTA partials to dg."""
    rpc = _small_rpc(D, M, FMAX_RING, GAIN_MIN_CTAS)  # each extra CTA adds a row of dg atomics
    fn, rpc, cps = _dgk_fn(D, None if rpc == _cfg(D, FMAX_RING)[1] else rpc)
    P = min((M + rpc - 1) // rpc, _sm_count(dev) * cps)
    zero_prefetch.launch(dg, x, d, a, min(M, P * rpc))
    fn(x, g, d, a, q, o1, o2, dg, M, eps, P)


def _sm_count(dev):
    n = _SMS.get(dev)
    if n is None:
        n = _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return n
