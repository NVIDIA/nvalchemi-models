# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute


@cute.jit
def _mwait(ptr, phase):
    while not cute.arch.mbarrier_try_wait(ptr, phase):
        pass


F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
U32 = cutlass.Uint32

DH = 128
KA = 32
KW = 64
PRO_W = 1
PRO_A = 2
NCW = 8
WARP_W = 8
WARP_MMA = 9
WARP_A = 10
NTHR = 32 * 11
SMEM_BUDGET = 225 * 1024
W_ST = 128 * KW * 2
X3_TERMS = (2, 1, 0)


def _f32_layout(rows: int, nst: int):
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    return cute.tile_to_shape(atom, (rows, KA, nst), (0, 1, 2))


def _f32_layout_one(rows: int):
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 32), stride=(32, 1))
    )
    return cute.tile_to_shape(atom, (rows, KA), (0, 1))


def _v8_tk(rows: int) -> int:
    tk = 1
    while tk * 2 <= min(KA // 8, (32 * NCW) // min(rows, 32 * NCW)):
        tk *= 2
    return tk


def _v8(dtype, rows: int):
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128)
    tr = min(rows, 32 * NCW)
    tk = 1
    while tk * 2 <= min(KA // 8, (32 * NCW) // tr):
        tk *= 2
    return cute.make_tiled_copy_tv(
        atom, cute.make_layout((tr, tk), stride=(1, tr)), cute.make_layout((1, 8))
    )


@cute.jit
def _split(
    src: cute.Tensor,
    dh: cute.Tensor,
    dm: cute.Tensor,
    dl: cute.Tensor,
    r8: cute.Tensor,
    u8: cute.Tensor,
    th: cute.Tensor,
    tm: cute.Tensor,
    tl: cute.Tensor,
):
    for m in cutlass.range_constexpr(cute.size(src.shape[1])):
        for k in cutlass.range_constexpr(cute.size(src.shape[2])):
            cute.autovec_copy(src[None, m, k], r8)
            hf = cute.recast_tensor(u8, F32)
            hw = cute.recast_tensor(th, U32)
            mw = cute.recast_tensor(tm, U32)
            th.store(r8.load().to(BF16))
            for i in cutlass.range_constexpr(4):
                u8[2 * i] = hw[i] << 16
                u8[2 * i + 1] = hw[i] & U32(0xFFFF0000)
            for i in cutlass.range_constexpr(4):
                r8[2 * i], r8[2 * i + 1] = cute.arch.sub_packed_f32x2(
                    (r8[2 * i], r8[2 * i + 1]), (hf[2 * i], hf[2 * i + 1])
                )
            tm.store(r8.load().to(BF16))
            for i in cutlass.range_constexpr(4):
                u8[2 * i] = mw[i] << 16
                u8[2 * i + 1] = mw[i] & U32(0xFFFF0000)
            for i in cutlass.range_constexpr(4):
                r8[2 * i], r8[2 * i + 1] = cute.arch.sub_packed_f32x2(
                    (r8[2 * i], r8[2 * i + 1]), (hf[2 * i], hf[2 * i + 1])
                )
            tl.store(r8.load().to(BF16))
            cute.autovec_copy(th, dh[None, m, k])
            cute.autovec_copy(tm, dm[None, m, k])
            cute.autovec_copy(tl, dl[None, m, k])


@cute.jit
def _promote(
    tld: cute.TiledCopy,
    thr_ld,
    tmem_ptr,
    acc_layout,
    epi_tiler,
    racc: cute.Tensor,
    v0: cute.Tensor,
    pslot,
    half,
    BN: cutlass.Constexpr,
    NSUB: cutlass.Constexpr,
    NCHH: cutlass.Constexpr,
    K64: cutlass.Constexpr,
):
    if cutlass.const_expr(K64):
        c0, c1 = F32(2.0**-24), F32(0.0)
        if cute.arch.lane_idx() % 2 == 1:
            c0, c1 = F32(0.0), F32(2.0**-24)
    for s in cutlass.range_constexpr(NSUB):
        tsrc = thr_ld.partition_S(
            cute.zipped_divide(
                cute.make_tensor(tmem_ptr + (pslot * NSUB + s) * BN, acc_layout), epi_tiler
            )
        )
        for ch in cutlass.range_constexpr(NCHH):
            cute.copy(tld, tsrc[None, None, half * NCHH + ch], v0)
            if cutlass.const_expr(K64):
                for e in cutlass.range_constexpr(0, cute.size(v0), 2):
                    t0, t1 = cute.arch.fma_packed_f32x2(
                        (v0[e], v0[e + 1]), (c0, c1), (v0[e], v0[e + 1])
                    )
                    racc[e, s * NCHH + ch], racc[e + 1, s * NCHH + ch] = cute.arch.fma_packed_f32x2(
                        (t0, t1),
                        (F32(1.0), F32(1.0)),
                        (racc[e, s * NCHH + ch], racc[e + 1, s * NCHH + ch]),
                    )
            else:
                for e in cutlass.range_constexpr(0, cute.size(v0), 2):
                    racc[e, s * NCHH + ch], racc[e + 1, s * NCHH + ch] = cute.arch.add_packed_f32x2(
                        (racc[e, s * NCHH + ch], racc[e + 1, s * NCHH + ch]), (v0[e], v0[e + 1])
                    )


def _nacc(BN: int, NSUB: int, TW: bool) -> int:
    """Partial slots after reserving two independent 64-K TMEM weight banks."""
    cols = 512 - (2 * NSUB * (KW // 2) if TW else 0)
    return min(8, cols // (NSUB * BN))


def _tmem_weight(BN: int, NSUB: int) -> bool:
    """The weight A operand goes through TMEM (tcgen05.cp) when at least two partial slots still fit."""
    return _nacc(BN, NSUB, True) >= 2
