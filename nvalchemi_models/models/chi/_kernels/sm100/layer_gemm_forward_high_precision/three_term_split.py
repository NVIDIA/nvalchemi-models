# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""On-chip exact three-term bf16 split of one fp32 row chunk (32 k values) straight into TMEM."""

import cutlass
import cutlass.cute as cute

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
U32 = cutlass.Uint32


def gate_blocks(phase, n, hq):
    """qkv_norm: 128-column gate-basis blocks per gate group, GW / 128 = (N / 128 - 3 hq) / 2 (from the weight's rows)."""
    return (n // 128 - 3 * int(hq)) // 2 if phase == 0 else 0


@cute.jit
def split_row(
    fbase,
    row,
    x8: cute.Tensor,
    xa: cute.Tensor,
    xb: cute.Tensor,
    r8: cute.Tensor,
    tu: cute.Tensor,
    tv: cute.Tensor,
    ph: cute.Tensor,
    pm: cute.Tensor,
    pl: cute.Tensor,
    tst4: cute.TiledCopy,
    dh: cute.Tensor,
    dm: cute.Tensor,
    dl: cute.Tensor,
    half,
    HALF_HI: cutlass.Constexpr = False,
):
    """``fbase``: smem byte address of the 128 x 32 fp32 swizzled tile; ``row``: this thread's row; the pieces of the 8 k values of group ``c2`` go to TMEM chunk ``half * 4 + c2`` of ``dh`` / ``dm`` / ``dl``."""
    split_row_p2(
        fbase,
        row,
        x8,
        xa,
        xb,
        r8,
        tu,
        tv,
        ph,
        pm,
        pl,
        tst4,
        dh,
        dm,
        dl,
        half,
        F32(0.0),
        x8,
        False,
        HALF_HI,
    )


@cute.jit
def split_row_p2(
    fbase,
    row,
    x8: cute.Tensor,
    xa: cute.Tensor,
    xb: cute.Tensor,
    r8: cute.Tensor,
    tu: cute.Tensor,
    tv: cute.Tensor,
    ph: cute.Tensor,
    pm: cute.Tensor,
    pl: cute.Tensor,
    tst4: cute.TiledCopy,
    dh: cute.Tensor,
    dm: cute.Tensor,
    dl: cute.Tensor,
    half,
    rs,
    gbox: cute.Tensor,
    FUSE: cutlass.Constexpr,
    HALF_HI: cutlass.Constexpr = False,
):
    """``split_row`` with the P2 prologue fused (``FUSE``): the smem tile holds the row source (``v`` of PRO 2 / 3, ``x_res`` of PRO 1), ``rs`` is this row's rsqrt(mean(v^2) + eps) from the rows launch (0: masked row) and ``gbox`` the box's 32 ``g_b`` values (smem, TMA-loaded with the box: broadcast reads into the ``xa`` / ``xb`` scratch), so the split operand is ``A = (v * rs) * g_b`` in fp32 (packed round-to-nearest multiplies in the rows kernel's operation order: bitwise the chain's A), exactly +0 on masked rows."""
    mask = U32(0xFFFF0000)
    hf = r8
    uw = cute.recast_tensor(r8, U32)
    pw = (cute.recast_tensor(ph, U32), cute.recast_tensor(pm, U32))
    for c2 in cutlass.range_constexpr(4):
        for c1 in cutlass.range_constexpr(2):
            cp = cute.make_ptr(
                F32,
                fbase + row * 128 + (((row % 8) ^ (2 * c2 + c1)) * 16),
                cute.AddressSpace.smem,
                assumed_align=16,
            )
            cute.autovec_copy(
                cute.make_tensor(cp, cute.make_layout(4)), cute.local_tile(x8, (4,), (c1,))
            )
            if cutlass.const_expr(FUSE):
                g4 = xa if c1 == 0 else xb
                cute.autovec_copy(cute.local_tile(gbox, (4,), (2 * c2 + c1,)), g4)
                for i in cutlass.range_constexpr(2):
                    e = 4 * c1 + 2 * i
                    t0, t1 = cute.arch.mul_packed_f32x2((x8[e], x8[e + 1]), (rs, rs))
                    x8[e], x8[e + 1] = cute.arch.mul_packed_f32x2(
                        (t0, t1), (g4[2 * i], g4[2 * i + 1])
                    )
        if cutlass.const_expr(FUSE):
            if rs == F32(0.0):
                x8.fill(0.0)
        r = x8.load()
        if cutlass.const_expr(HALF_HI):
            cute.recast_tensor(ph, BF16).store((x8.load() * F32(0.5)).to(BF16))
        else:
            cute.recast_tensor(ph, BF16).store(r.to(BF16))
        for i in cutlass.range_constexpr(4):
            wv = pw[0][i]
            uw[2 * i] = wv * U32(65536)
            uw[2 * i + 1] = wv & mask
        if cutlass.const_expr(HALF_HI):
            for i in cutlass.range_constexpr(4):
                x8[2 * i], x8[2 * i + 1] = cute.arch.fma_packed_f32x2(
                    (F32(-2.0), F32(-2.0)), (hf[2 * i], hf[2 * i + 1]), (x8[2 * i], x8[2 * i + 1])
                )
            r = x8.load()
        else:
            r = r - hf.load()
        cute.recast_tensor(pm, BF16).store(r.to(BF16))
        for i in cutlass.range_constexpr(4):
            wv = pw[1][i]
            uw[2 * i] = wv * U32(65536)
            uw[2 * i + 1] = wv & mask
        r = r - hf.load()
        cute.recast_tensor(pl, BF16).store(r.to(BF16))
        cute.copy(tst4, ph, dh[None, None, half * 4 + c2])
        cute.copy(tst4, pm, dm[None, None, half * 4 + c2])
        cute.copy(tst4, pl, dl[None, None, half * 4 + c2])


@cute.jit
def zero_dead_rows(mY: cute.Tensor, bid, G, Mrows, hq, gwb, lane):
    """Scatter qkv output: the dense heads' q / k / v column blocks (128-column blocks ``hq ..``, ``3 hq + gwb ..``, ``5 hq + gwb ..``, ``hq`` blocks each) of CTA ``bid``'s slice of the rows (``G`` CTAs) are exact zeros, stored by one warp; disjoint from every GEMM store."""
    z4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    z4.fill(0.0)
    rpc = (Mrows + G - 1) // G
    r_lo = bid * rpc
    r_hi = r_lo + rpc
    if r_hi > Mrows:
        r_hi = Mrows
    q4 = hq * 32
    for r in cutlass.range(r_lo, r_hi):
        yrow = mY[r, None]
        for j in cutlass.range(lane, 3 * q4, 32):
            b = j // q4
            col4 = (1 + 2 * b) * q4 + (j - b * q4)
            if b >= 1:
                col4 = col4 + gwb * 32
            cute.autovec_copy(z4, cute.local_tile(yrow, (4,), (col4,)))
