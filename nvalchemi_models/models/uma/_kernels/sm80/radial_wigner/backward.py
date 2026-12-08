# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# UMA-S radial-FC3 / Wigner backward fusion — CuTe DSL, SM80 (A100).
#
# Two fused kernels per call, no [E,1536] radial / grad-radial arenas:
#   kern_dx_ws: per 128-edge tile, per group 0..11 in order: grad_radial tile is formed on the fly
#             from gm / wigner / gathered x (4 producer warps, 32 rows each, gather 4 rows x 128 B per instruction), split
#             RNE into three BF16 planes published to a native-K shared exchange (ldmatrix A operand); the six products
#             (a2b0,a1b1,a0b2,a1b0,a0b1,a0b0) accumulate grad_source in FP32 (cp.async B pipeline).
#   kern_wig: per 64-edge tile, source split into BF16x3 fragments retained in registers, radial
#             blocks recomputed with the same BF16x6 HMMA schedule (FP32 bias), then the FP32 Wigner
#             adjoint (gy -> grad_x atomics, grad_wigner) is consumed immediately per l-block.
from __future__ import annotations

import cuda.bindings.driver as cuda  # noqa: TCH002 - CuTe evaluates launch annotations.
import cutlass
import cutlass.cute as cute
import cutlass.memory
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import warp
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from nvalchemi_models._kernels.fastf32.bf16x6.decomposition import split_fp32_vector
from nvalchemi_models.models.uma._kernels.common.radial_wigner_math import (
    PAIRS,
    ordered_dot,
    ordered_dot_pair,
)

from ._barriers import barrier_arrive, barrier_sync

CH = 128
NST = 2  # dX K32 weight stages (two 24-KiB stages plus exchange fit 100-KiB carveout)
F32B = 4
# kern_dx smem (elements)
DX_SB_STAGE = 3 * 128 * 32  # bf16 per stage: 3 planes x 128 n x 32 k (64 B rows)
N_IT_DX = 96  # 12 groups x 8 k-steps
DX_TILE = 128
DX_NCW = 4  # consumer warps (and producer warps); 32 rows each
DX_NTHR = 32 * DX_NCW  # consumer threads (block = 2 * DX_NTHR)
DX_ROWS_W = 32  # rows per consumer / producer warp (two m16 tiles)
DX_WST = 36  # shared Wigner-coefficient row stride (floats)

PRODUCTS = ((2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0))


@cute.jit
def ld4(base: Int64, off: Int32):
    p = cute.make_ptr(Float32, base + Int64(off) * 4, cutlass.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(p, cute.make_layout((4,))).load()


@dsl_user_op
def red_f32(addr: Int64, v: Float32, *, loc=None, ip=None):
    # fire-and-forget FP32 reduction into global memory (red, not atom: no return value awaited)
    ptr = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=4)
    prims.red(
        "add",
        "f32",
        ptr.llvm_ptr,
        v,
        mem_order="relaxed",
        mem_scope="gpu",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load4_cache(addr: Int64, reuse: cutlass.Constexpr, *, loc=None, ip=None):
    ptr = cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16)
    values = prims.load_ext(
        ptr.llvm_ptr,
        dtype=Float32,
        count=4,
        evict="last" if reuse else "first",
        loc=loc,
        ip=ip,
    )
    return tuple(values[i] for i in range(4))


@cute.jit
def ld4_stream(base: Int64, off: Int32):
    vals = load4_cache(base + Int64(off) * 4, False)
    out = cute.make_rmem_tensor((4,), Float32)
    for i in cutlass.range_constexpr(4):
        out[i] = vals[i]
    return out.load()


@cute.jit
def ld4_reuse(base: Int64, off: Int64):
    vals = load4_cache(base + Int64(off) * 4, True)
    out = cute.make_rmem_tensor((4,), Float32)
    for i in cutlass.range_constexpr(4):
        out[i] = vals[i]
    return out.load()


@cute.jit
def ld1(base: Int64, off: Int64):
    p = cute.make_ptr(Float32, base + Int64(off) * 4, cutlass.AddressSpace.gmem, assumed_align=4)
    return p.load()


@cute.jit
def st4(base: Int64, off: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32):
    p = cute.make_ptr(Float32, base + Int64(off) * 4, cutlass.AddressSpace.gmem, assumed_align=16)
    t = cute.make_tensor(p, cute.make_layout((4,)))
    t[0] = v0
    t[1] = v1
    t[2] = v2
    t[3] = v3


@cute.jit
def perm16(w: Int32):
    # n/k index within a 16-block -> channel: {2t,2t+1,8+2t,9+2t} -> {4t,4t+1,4t+2,4t+3}
    return ((w % 8) // 2) * 4 + (w % 2) + (w // 8) * 2


@cute.jit
def cp16(dst_ptr, src_base: Int64, src_elem: Int32):
    sp = cute.make_ptr(
        BFloat16,
        src_base + Int64(src_elem) * 2,
        cutlass.AddressSpace.gmem,
        assumed_align=16,
    )
    prims.cp_async_shared_global(dst_ptr.llvm_ptr, sp.llvm_ptr, 16, "cg")


@cute.jit
def set_afrag(fA, q0: cute.TensorSSA, q1: cute.TensorSSA):
    # A fragment ((2,2,2),1,1): e0,e1 = row g ch0,1 ; e2,e3 = row g+8 ch0,1 ; e4,e5 = row g ch2,3 ; e6,e7 = row g+8 ch2,3
    fA[0] = q0[0]
    fA[1] = q0[1]
    fA[2] = q1[0]
    fA[3] = q1[1]
    fA[4] = q0[2]
    fA[5] = q0[3]
    fA[6] = q1[2]
    fA[7] = q1[3]


@dsl_user_op
def wg_ldmatrix_x4(sptr, *, loc=None, ip=None):
    # Each address-lane octet supplies one 8x8 matrix; the four returned words
    # correspond to n0/K0, n0/K8, n8/K0, n8/K8 in the B fragment.
    values = prims.ldmatrix(sptr.llvm_ptr, 4, "row", loc=loc, ip=ip)
    return tuple(Uint32(values[i]) for i in range(4))


@cute.jit
def wg_load_bfrag_matrix(fB, sptr):
    words = wg_ldmatrix_x4(sptr)
    packed = cute.recast_tensor(fB, Uint32)
    for i in cutlass.range_constexpr(4):
        packed[i] = words[i]


@cute.jit
def wg_load_source(base: Int64, off: Int64):
    # Native HMMA K ownership: two values from each 8-column half of K16.
    p = cute.make_ptr(Float32, base + Int64(off) * 4, cutlass.AddressSpace.gmem, assumed_align=8)
    lo = cute.make_tensor(p, cute.make_layout((2,))).load()
    hi = cute.make_tensor(p + 8, cute.make_layout((2,))).load()
    out = cute.make_rmem_tensor((4,), Float32)
    out[0] = lo[0]
    out[1] = lo[1]
    out[2] = hi[0]
    out[3] = hi[1]
    return out.load()


@cute.jit
def acc_row(acc, row: cutlass.Constexpr):
    # C fragment ((2,2),1,2): row g -> e0,e1,e4,e5 ; row g+8 -> e2,e3,e6,e7 (4 consecutive channels)
    tmp = cute.make_rmem_tensor((4,), Float32)
    if cutlass.const_expr(row == 0):
        tmp[0] = acc[0]
        tmp[1] = acc[1]
        tmp[2] = acc[4]
        tmp[3] = acc[5]
    else:
        tmp[0] = acc[2]
        tmp[1] = acc[3]
        tmp[2] = acc[6]
        tmp[3] = acc[7]
    return tmp.load()


@cute.jit
def quad_sum(v: Float32):
    v = v + cute.arch.shuffle_sync_bfly(v, offset=2, mask=-1, mask_and_clamp=31)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=1, mask=-1, mask_and_clamp=31)
    return v


# per radial pair p: (gm tensor, column of the first gm block, column of the second gm block or -1,
#                     first x row, number of x rows, wigner column base of y-row A, wigner column base of y-row B or -1)
#   p0: g0*y0            p1: g1*y1[1]            p2: g2*y2[2]
#   p3: g3*y1[2]+g5*y1[0] p4: g4*y2[3]+g6*y2[1]  p5: g7*y2[4]+g8*y2[0]
DX_PAIR = tuple(
    (
        outs[0][0],
        2 * CH * outs[0][1],
        2 * CH * outs[1][1] if len(outs) == 2 else -1,
        first_x,
        rows,
        outs[0][2],
        outs[1][2] if len(outs) == 2 else -1,
    )
    for first_x, rows, outs in PAIRS
)


@cute.jit
def dx_issue_stage(itp: Int32, sB, tid: Int32, wbb_a: Int64, wbs_a: Int64):
    # One K32 stage per issue: four adjacent 16-byte chunks per packed N row.
    # The 64-byte row swizzle feeds row bits 1:2 into sector bits 0:1.
    grp = itp >> 2
    k = itp & 3
    stage = itp & 1
    for i in cutlass.range_constexpr(1536 // DX_NTHR):
        c = tid + DX_NTHR * i
        plane = c // 512
        rem = c % 512
        nn = rem // 4
        sector = rem % 4
        prow = (nn // 16) * 16 + perm16(nn % 16)
        koff = k * 32 + sector * 8
        dst = (
            sB.iterator
            + stage * DX_SB_STAGE
            + plane * 4096
            + nn * 32
            + (sector ^ ((nn // 2) & 3)) * 8
        )
        if cutlass.const_expr((i * DX_NTHR) // 512 == ((i + 1) * DX_NTHR - 1) // 512):
            pl = (i * DX_NTHR) // 512
            if cutlass.const_expr(pl == 0):
                cp16(dst, wbb_a, (grp * 128 + prow) * 128 + koff)
            else:
                cp16(dst, wbs_a, (((pl - 1) * 12 + grp) * 128 + prow) * 128 + koff)
        else:
            gsel = grp if plane == 0 else ((plane - 1) * 12 + grp)
            base = wbb_a if plane == 0 else wbs_a
            cp16(dst, base, (gsel * 128 + prow) * 128 + koff)


DX_XSTEP = 3 * DX_TILE * 16  # bf16 per exchange step buffer (3 planes x 128 rows x 16 k, 12 KB)
DX_NXB = 4  # exchange step buffers: two 2-step units in flight
GM_WIDTH = (768, 1024, 512)


@dsl_user_op
def sts64(sptr, w0: Uint32, w1: Uint32, *, loc=None, ip=None):
    # one 8-byte shared store (two packed BF16 pairs)
    values = cute.make_rmem_tensor((2,), Uint32)
    values[0], values[1] = w0, w1
    prims.store_ext(values.load().ir_value(loc=loc, ip=ip), sptr.llvm_ptr, loc=loc, ip=ip)


@cute.jit
def dx_publish_row(gr: cute.TensorSSA, dst):
    # RNE split of four FP32 grad-radial values into three BF16 planes; each plane is one 8 B store
    # into the native-K exchange row (planes are DX_TILE*16 elements apart).
    q0, q1, q2 = split_fp32_vector(gr)
    qs = (q0, q1, q2)
    for q in cutlass.range_constexpr(3):
        tmp = cute.make_rmem_tensor((4,), BFloat16)
        for c in cutlass.range_constexpr(4):
            tmp[c] = qs[q][c]
        pk = cute.recast_tensor(tmp, Uint32)
        sts64(dst + q * (DX_TILE * 16), pk[0], pk[1])


@cute.kernel
def _source_gradient_kernel(
    gm0_a: Int64,
    gm1_a: Int64,
    gm2_a: Int64,
    wig_a: Int64,
    xf_a: Int64,
    eidx_a: Int64,
    wbb_a: Int64,
    wbs_a: Int64,
    gs_a: Int64,
    E: Int32,
):
    # Four producer warps form grad-radial for 32 rows each; four consumer warps accumulate grad-source for
    # 32 rows each (two m16 tiles, so every weight fragment read from shared memory feeds two HMMAs).
    # Producers gather 4 rows x 128 B per warp instruction (8 lanes x 16 B per row, 32 channels = two K16
    # steps) and publish native-K BF16 planes into a 4-step exchange ring (two 2-step units in flight);
    # consumers read A and B fragments with ldmatrix.x4 from XOR-swizzled tiles.
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    w = tid // 32
    lane = tid % 32
    g = lane // 4
    t = lane % 4
    w4 = w % DX_NCW
    e_base = bid * DX_TILE
    smem = cutlass.memory.SmemAllocator()
    sB = smem.allocate_tensor(BFloat16, cute.make_layout((NST * DX_SB_STAGE,)), byte_alignment=128)
    sIdx = smem.allocate_tensor(Int32, cute.make_layout((2 * DX_TILE,)), byte_alignment=16)
    sA = smem.allocate_tensor(BFloat16, cute.make_layout((DX_NXB * DX_XSTEP,)), byte_alignment=128)
    sW = smem.allocate_tensor(Float32, cute.make_layout((DX_TILE * DX_WST,)), byte_alignment=16)
    if tid < DX_TILE:
        ec = e_base + tid
        if ec >= E:
            ec = E - 1
        pi = cute.make_ptr(Int32, eidx_a, cutlass.AddressSpace.gmem, assumed_align=4)
        sIdx[tid] = Int32(pi[Int64(ec)])
        sIdx[DX_TILE + tid] = Int32(pi[Int64(E) + ec])
    # the tile's 35 Wigner coefficients per row -> padded shared table (row stride DX_WST words: the four rows
    # of one producer gather instruction land in distinct banks; the eight lanes of a row broadcast)
    for k in cutlass.range_constexpr((DX_TILE * 35 + 2 * DX_NTHR - 1) // (2 * DX_NTHR)):
        idx = tid + 2 * DX_NTHR * k
        if idx < DX_TILE * 35:
            r = idx // 35
            c = idx % 35
            er = e_base + r
            if er >= E:
                er = E - 1
            sW[r * DX_WST + c] = ld1(wig_a, Int64(er) * 35 + c)
    if w < DX_NCW:
        for s in cutlass.range_constexpr(NST - 1):
            dx_issue_stage(Int32(s), sB, tid, wbb_a, wbs_a)
            cute.arch.cp_async_commit_group()
    cute.arch.sync_threads()
    if w >= DX_NCW:
        # ---------------- producer warps ----------------
        sh = (
            lane // 16
        )  # K16 step of the 2-step unit this lane's channels belong to (per half-warp)
        rq = (lane // 4) % 4  # row within a 4-row group
        c16 = (lane % 4) * 4  # channel offset within that K16 step
        cq = sh * 4 + (lane % 4)  # 16 B column within the 128 B (32-channel) row segment
        ecs = cute.make_rmem_tensor((8,), Int32)
        srcs = cute.make_rmem_tensor((8,), Int32)
        tgts = cute.make_rmem_tensor((8,), Int32)
        for i in cutlass.range_constexpr(8):
            rr = w4 * DX_ROWS_W + rq + 4 * i
            e = e_base + rr
            ecs[i] = e if e < E else E - 1
            srcs[i] = sIdx[rr]
            tgts[i] = sIdx[DX_TILE + rr]
        wb = (w4 * DX_ROWS_W + rq) * DX_WST  # shared coefficient row of this lane's 4-row group 0
        # exchange destination of this lane: plane 0, row rq of 4-row group 0, channel c16 (k-half swizzled per group)
        xrow = sA.iterator + (w4 * DX_ROWS_W + rq) * 16
        for p in cutlass.range_constexpr(6):
            sel, colA, colB, lb, nl, ca, cb = DX_PAIR[p]
            gm_a = (gm0_a, gm1_a, gm2_a)[sel]
            gm_w = GM_WIDTH[sel]
            for side in cutlass.range(2):
                for kk2 in cutlass.range(4):
                    u = (2 * p + side) * 4 + kk2  # 2-step unit (K16 steps 2u, 2u+1)
                    if u >= 2:
                        # unit u-2 (same buffers) consumed by every consumer warp
                        if (u & 1) == 0:
                            barrier_sync(barrier_id=10, number_of_threads=2 * DX_NTHR)
                        else:
                            barrier_sync(barrier_id=11, number_of_threads=2 * DX_NTHR)
                    chb = kk2 * 32 + 4 * cq
                    xdst = xrow + ((2 * u + sh) & 3) * DX_XSTEP
                    # rows are processed in batches: every global load / coefficient read of the batch is issued
                    # before its first FMA, so the batch pays one memory latency instead of one per row
                    nbr = 8 if nl == 1 else 4
                    for bt in cutlass.range_constexpr(8 // nbr):
                        xv = cute.make_rmem_tensor((nbr, nl, 4), Float32)
                        gv = cute.make_rmem_tensor((nbr, 2, 4), Float32)
                        cw = cute.make_rmem_tensor((nbr, 2, nl), Float32)
                        for ii in cutlass.range_constexpr(nbr):
                            i = bt * nbr + ii
                            node = tgts[i] if side == 1 else srcs[i]
                            xb = xf_a + Int64(node) * (1152 * 4)
                            for j in cutlass.range_constexpr(nl):
                                xv[ii, j, None] = ld4_reuse(xb, (lb + j) * 128 + chb)
                            gb = gm_a + Int64(ecs[i]) * (gm_w * 4)
                            gv[ii, 0, None] = ld4_stream(gb, colA + side * 128 + chb)
                            if cutlass.const_expr(colB >= 0):
                                gv[ii, 1, None] = ld4_stream(gb, colB + side * 128 + chb)
                            for j in cutlass.range_constexpr(nl):
                                cw[ii, 0, j] = sW[wb + (4 * i) * DX_WST + ca + j]
                                if cutlass.const_expr(colB >= 0):
                                    cw[ii, 1, j] = sW[wb + (4 * i) * DX_WST + cb + j]
                        for ii in cutlass.range_constexpr(nbr):
                            i = bt * nbr + ii
                            x_rows = tuple(xv[ii, j, None].load() for j in range(nl))
                            coeff_a = tuple(cw[ii, 0, j] for j in range(nl))
                            if cutlass.const_expr(colB >= 0):
                                ya, yb = ordered_dot_pair(
                                    x_rows,
                                    coeff_a,
                                    tuple(cw[ii, 1, j] for j in range(nl)),
                                    nl,
                                    zero_init=True,
                                )
                                gr = ordered_dot(
                                    (gv[ii, 0, None].load(), gv[ii, 1, None].load()),
                                    (ya, yb),
                                    2,
                                )
                            else:
                                ya = ordered_dot(x_rows, coeff_a, nl, zero_init=True)
                                gr = gv[ii, 0, None].load() * ya
                            dx_publish_row(gr, xdst + (4 * i) * 16 + (c16 ^ ((i & 1) * 8)))
                    if (u & 1) == 0:
                        barrier_arrive(barrier_id=8, number_of_threads=2 * DX_NTHR)
                    else:
                        barrier_arrive(barrier_id=9, number_of_threads=2 * DX_NTHR)
    else:
        # ---------------- consumer warps ----------------
        op = warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 16, 16)
        )
        accs = tuple(
            tuple(
                cute.make_rmem_tensor(cute.make_layout(((2, 2), 1, 2)), Float32) for _ in range(8)
            )
            for _ in range(2)
        )
        for mt in cutlass.range_constexpr(2):
            for nb in cutlass.range_constexpr(8):
                accs[mt][nb].fill(0.0)
        # Both K16 A sets are retained before the unchanged exchange release.
        fA = tuple(
            tuple(
                tuple(
                    cute.make_rmem_tensor(cute.make_layout(((2, 2, 2), 1, 1)), BFloat16)
                    for _ in range(3)
                )
                for _ in range(2)
            )
            for _ in range(2)
        )
        # One N16 B bank; refill each plane only after its last product.
        fB = tuple(
            cute.make_rmem_tensor(cute.make_layout(((2, 2), 2, 1)), BFloat16) for _ in range(3)
        )
        partial = tuple(cute.make_rmem_tensor_like(accs[0][0]) for _ in range(2))
        ar = lane % 16
        akh = lane // 16
        apb = sA.iterator + w4 * (DX_ROWS_W * 16) + ar * 16 + (akh ^ ((ar // 4) & 1)) * 8
        bn = (lane % 8) + (lane // 16) * 8
        bkh = (lane // 8) % 2
        sbb = sB.iterator + bn * 32
        for u in cutlass.range(N_IT_DX // 2):
            # The previous K32 stage is complete before its slot is reused.
            cute.arch.cp_async_wait_group(0)
            barrier_sync(barrier_id=7, number_of_threads=DX_NTHR)
            if u + 1 < N_IT_DX // 2:
                dx_issue_stage(u + 1, sB, tid, wbb_a, wbs_a)
            cute.arch.cp_async_commit_group()
            # unit u (steps 2u, 2u+1) published by every producer warp
            if (u & 1) == 0:
                barrier_sync(barrier_id=8, number_of_threads=2 * DX_NTHR)
            else:
                barrier_sync(barrier_id=9, number_of_threads=2 * DX_NTHR)
            sbu = sbb + (u & 1) * DX_SB_STAGE
            for s in cutlass.range_constexpr(2):
                ap = apb + ((2 * u + s) & 3) * DX_XSTEP
                for mt in cutlass.range_constexpr(2):
                    for q in cutlass.range_constexpr(3):
                        wg_load_bfrag_matrix(fA[s][mt][q], ap + mt * 256 + q * DX_TILE * 16)
                if cutlass.const_expr(s == 1):
                    # Both steps are now register-resident, exactly as required
                    # by the original release before any unit-A slot refill.
                    if (u & 1) == 0:
                        barrier_arrive(barrier_id=10, number_of_threads=2 * DX_NTHR)
                    else:
                        barrier_arrive(barrier_id=11, number_of_threads=2 * DX_NTHR)
            sb0 = sbu + ((bkh ^ ((bn // 2) & 3)) * 8)
            for q in cutlass.range_constexpr(3):
                wg_load_bfrag_matrix(fB[q], sb0 + q * 4096)
            for nb in cutlass.range_constexpr(8):
                for mt in cutlass.range_constexpr(2):
                    partial[mt].fill(0.0)
                for s in cutlass.range_constexpr(2):
                    for pr in cutlass.range_constexpr(6):
                        qa, qb = PRODUCTS[pr]
                        for mt in cutlass.range_constexpr(2):
                            cute.gemm(
                                tiled_mma,
                                partial[mt],
                                fA[s][mt][qa],
                                fB[qb],
                                partial[mt],
                            )
                        if cutlass.const_expr(pr == 2 or pr == 4 or pr == 5):
                            plane = 2 if pr == 2 else (1 if pr == 4 else 0)
                            if cutlass.const_expr(s == 0):
                                sb1 = sbu + (((2 + bkh) ^ ((bn // 2) & 3)) * 8)
                                wg_load_bfrag_matrix(fB[plane], sb1 + plane * 4096 + nb * 512)
                            elif cutlass.const_expr(nb < 7):
                                wg_load_bfrag_matrix(fB[plane], sb0 + plane * 4096 + (nb + 1) * 512)
                # Same qualified policy: twelve products over BK32, then RN add.
                for mt in cutlass.range_constexpr(2):
                    for value_idx in cutlass.range_constexpr(cute.size(partial[mt])):
                        coord = cute.idx2crd(value_idx, partial[mt].shape)
                        accs[mt][nb][coord] = cute.math.add(
                            accs[mt][nb][coord],
                            partial[mt][coord],
                            rounding=cute.math.RoundingMode.NEAREST_EVEN,
                            ftz=False,
                        )
        cute.arch.cp_async_wait_group(0)
        for mt in cutlass.range_constexpr(2):
            e0 = e_base + w4 * DX_ROWS_W + mt * 16 + g
            e1 = e0 + 8
            for nb in cutlass.range_constexpr(8):
                cho = nb * 16 + 4 * t
                if e0 < E:
                    st4(
                        gs_a,
                        Int64(e0) * CH + cho,
                        accs[mt][nb][0],
                        accs[mt][nb][1],
                        accs[mt][nb][4],
                        accs[mt][nb][5],
                    )
                if e1 < E:
                    st4(
                        gs_a,
                        Int64(e1) * CH + cho,
                        accs[mt][nb][2],
                        accs[mt][nb][3],
                        accs[mt][nb][6],
                        accs[mt][nb][7],
                    )


# --------------------------------------------------------------------------------------------
# kernel B: radial recompute -> gy -> grad_x (atomics) + grad_wigner   (warp-specialized)
#
# 64-edge tiles, 8 warps, one CTA per SM.
#   warps 0-3 (GEMM):  per pass (side x 32-channel chunk) recompute three radial groups for 16 rows each
#                      with the BF16x6 HMMA schedule from a 2-slot cp.async weight ring (128 B rows, 4 K16 steps per slot), then publish the
#                      FP32 accumulators (C-fragment order) into a single shared exchange (released after consumption).
#   warps 4-7 (tail):  gather gm / x / wigner operands, add the FP32 bias, form gy and run the FP32 Wigner
#                      adjoint (grad_x through a per-warp transpose + same-node-merged atomics, grad_wigner
#                      partials into shared memory).
# Two phases, each producing three radial groups per pass:
#   phase 0: l-blocks 0 and 1 (pairs 0, 1, 3)  -> gy0 = [g0 r0], gy1 = [g5 r3, g1 r1, g3 r3]
#   phase 1: l-block 2         (pairs 2, 4, 5)  -> gy2 = [g8 r5, g6 r4, g2 r2, g4 r4, g7 r5]
# --------------------------------------------------------------------------------------------
WG_NST = 2  # weight ring slots; each slot holds 4 K16 steps (128 B per weight row)
WG_TILE = 64
WG_NWARP = 8
WG_NGW = 4  # GEMM warps
WG_NTHR = 32 * WG_NWARP
WG_SB_STAGE = (
    3 * 3 * 32 * 64
)  # bf16 per stage: (3 groups x 3 planes x 32 n rows) x 64 k; 128 B rows, 16 B chunks XOR-swizzled by n&7
WG_NSTAGE = 32  # 128 K16 steps / 4
WG_TR_STRIDE = 32  # floats per row of the per-warp transpose scratch (XOR-swizzled by row parity)
WG_TR_WARP = 8 * WG_TR_STRIDE
WG_XCH = WG_NGW * 12 * 32 * 4  # floats per exchange buffer: 4 warps x 12 float4 x 32 lanes
N_IT_WG = 128  # 2 phases x 2 sides x 4 chunks x 8 k-steps
BAR_GEMM = 1  # named barrier of the 4 GEMM warps
BAR_FULL = 2  # + buf : radial exchange buffer published
BAR_EMPTY = 4  # + buf : radial exchange buffer consumed
#   l=0: gy0 = [g0 r0] ; l=1: gy1 = [g5 r3, g1 r1, g3 r3] ; l=2: gy2 = [g8 r5, g6 r4, g2 r2, g4 r4, g7 r5]
G_TEN = ((0,), (1, 0, 1), (2, 1, 0, 1, 2))
G_COL = ((0,), (512, 256, 0), (256, 768, 512, 256, 0))
G_Q = ((0,), (1, 0, 1), (2, 1, 0, 1, 2))
L_NCOMP = (1, 3, 5)
L_LB = (0, 1, 4)
L_CBASE = (0, 1, 10)
PH_L = ((0, 1), (2,))
PH_PAIRS = ((0, 1, 3), (2, 4, 5))
PH_XR0 = (0, 4)  # first x row of the phase
PH_NXR = (4, 5)  # x rows of the phase
PH_UNITS = (((0, 0), (1, 0), (1, 1), (1, 2)), ((2, 0), (2, 1), (2, 2), (2, 3), (2, 4)))


def _ph_comps(ph):
    out = []
    qb = 0
    for l in PH_L[ph]:  # noqa: E741 - Angular degree follows the Wigner table and traced signature notation.
        for i in range(L_NCOMP[l]):
            out.append((G_TEN[l][i], G_COL[l][i], qb + G_Q[l][i]))  # noqa: PERF401
        qb += l + 1
    return tuple(out)


def _ph_cbase(ph):
    out = {}
    cb = 0
    for l in PH_L[ph]:  # noqa: E741 - Angular degree follows the Wigner table and traced signature notation.
        out[l] = cb
        cb += L_NCOMP[l]
    return out


PH_COMPS = (
    _ph_comps(0),
    _ph_comps(1),
)  # (gm tensor, column base, radial slot q) per gy component
PH_CBASE = (
    _ph_cbase(0),
    _ph_cbase(1),
)  # gy component base index per l-block within a phase


@cute.jit
def wg_issue_stage4(
    S: Int32, sB, tid: Int32, wfb_a: Int64, wfs_a: Int64, dbase: Int32, sb_elem: Int32
):
    # Stage S = K16 steps 4S..4S+3 of pass p = (S % 16) // 2 in phase S // 16, k-quarter kq = S % 2.
    # 288 weight rows (3 groups x 3 planes x 32 n) x 128 B: lanes 8j..8j+7 fetch one full row line each
    # (4 x 128 B requests per warp instruction instead of 16 x 32 B sectors), 18 chunks per thread.
    phase = S // 16
    p = (S % 16) // 2
    kq = S % 2
    side = p & 1
    chunk = p >> 1
    slot = S & 1
    sbase = sB.iterator + slot * WG_SB_STAGE
    tbase = side * 16384 + chunk * 4096 + kq * 64
    for i in cutlass.range_constexpr(18):
        q = i // 6
        plane = (i % 6) // 2
        pair = Int32(PH_PAIRS[0][q]) if phase == 0 else Int32(PH_PAIRS[1][q])
        if cutlass.const_expr(plane == 0):
            base = wfb_a
        else:
            base = wfs_a + Int64((plane - 1) * 12 * 16384 * 2)
        dst = sbase + ((q * 96 + plane * 32 + 16 * (i & 1)) * 64 + dbase)
        cp16(dst, base, tbase + pair * 32768 + (i & 1) * 2048 + sb_elem)


@cute.jit
def wg_load_bplane(
    fBb,
    sB,
    slot: Int32,
    kk: cutlass.Constexpr,
    q: cutlass.Constexpr,
    pl: cutlass.Constexpr,
    lane: Int32,
):
    # B fragments (both n16 blocks) of plane pl of group q, K16 step kk (0..3) of ring slot `slot`
    n = (lane % 8) + (lane // 16) * 8
    kh = (lane // 8) % 2
    nsw = lane % 8
    sb = (
        sB.iterator + slot * WG_SB_STAGE + (q * 96 + pl * 32 + n) * 64 + (((2 * kk + kh) ^ nsw) * 8)
    )
    for nb in cutlass.range_constexpr(2):
        wg_load_bfrag_matrix(fBb[nb][pl], sb + nb * (16 * 64))


@cute.jit
def wg_hmma_pair(tiled_mma, accs, fA, fB, sB, it: Int32, k: cutlass.Constexpr, lane: Int32):
    # Preserve the two-group interleave and each output's six-product/K16-RN order.
    # Reuse two N16 fragments (16 FP32 values) across the two independent N blocks.
    slot = (k >> 2) & 1
    kk = k & 3
    pairs = (((k, 0), (k, 1)), ((k, 2), (k + 1, 0)), ((k + 1, 1), (k + 1, 2)))
    partials = tuple(cute.make_rmem_tensor_like(accs[0][0]) for _ in range(2))
    n = (lane % 8) + (lane // 16) * 8
    kh = (lane // 8) % 2
    nsw = lane % 8
    for pi in cutlass.range_constexpr(3):
        (kA, qA), (kB, qB) = pairs[pi]
        if cutlass.const_expr(pi < 2):
            (next_kA, next_qA), (next_kB, next_qB) = pairs[pi + 1]
            next_slot = slot
            reload = True
        else:
            # First pair of the next K16-step pair (or next pass after k=6).
            next_kA = 0 if kk == 2 else kk + 2
            next_kB = next_kA
            next_qA, next_qB = 0, 1
            next_slot = (slot ^ 1) if kk == 2 else slot
            reload = it + 2 < N_IT_WG
        for nb in cutlass.range_constexpr(2):
            partials[0].fill(0.0)
            partials[1].fill(0.0)
            for pr in cutlass.range_constexpr(6):
                qa, qb = PRODUCTS[pr]
                cute.gemm(tiled_mma, partials[0], fA[kA][qa], fB[0][nb][qb], partials[0])
                cute.gemm(tiled_mma, partials[1], fA[kB][qa], fB[1][nb][qb], partials[1])
                if cutlass.const_expr(pr == 2 or pr == 4 or pr == 5):
                    pl = 2 if pr == 2 else (1 if pr == 4 else 0)
                    if reload:
                        # One original stage wait/barrier, never one per N block.
                        # The other N block's current operands are already registers.
                        if cutlass.const_expr(pi == 2 and kk == 2 and pr == 2 and nb == 0):
                            cute.arch.cp_async_wait_group(0)
                            barrier_sync(barrier_id=BAR_GEMM, number_of_threads=32 * WG_NGW)
                        sbA = (
                            sB.iterator
                            + next_slot * WG_SB_STAGE
                            + (next_qA * 96 + pl * 32 + n) * 64
                            + (((2 * (next_kA & 3) + kh) ^ nsw) * 8)
                            + nb * (16 * 64)
                        )
                        sbB = (
                            sB.iterator
                            + next_slot * WG_SB_STAGE
                            + (next_qB * 96 + pl * 32 + n) * 64
                            + (((2 * (next_kB & 3) + kh) ^ nsw) * 8)
                            + nb * (16 * 64)
                        )
                        wg_load_bfrag_matrix(fB[0][nb][pl], sbA)
                        wg_load_bfrag_matrix(fB[1][nb][pl], sbB)
            # Fold this N block once; the next N block starts from zero.
            for pair in cutlass.range_constexpr(2):
                q = qA if cutlass.const_expr(pair == 0) else qB
                total = accs[q][nb]
                partial = partials[pair]
                for value_idx in cutlass.range_constexpr(cute.size(partial)):
                    coord = cute.idx2crd(value_idx, partial.shape)
                    total[coord] = cute.math.add(
                        total[coord],
                        partial[coord],
                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                        ftz=False,
                    )


@cute.jit
def wg_gemm_pass(
    ph: cutlass.Constexpr,
    p: Int32,
    np: Int32,
    tiled_mma,
    accs,
    fA,
    fB,
    sB,
    sX,
    wfb_a: Int64,
    wfs_a: Int64,
    dbase: Int32,
    sb_elem: Int32,
    tid: Int32,
    w: Int32,
    lane: Int32,
    g: Int32,
    t: Int32,
    r0: Int32,
    r1: Int32,
):
    # All source fragments remain in registers across passes. Weight planes are refilled after their
    # last use. At each stage start (every 4 K16 steps) the barrier proves every warp is done with the
    # previous stage's slot, which then receives the stage after the current one (cp.async, 128 B rows).
    buf = Int32(0)
    for q in cutlass.range_constexpr(3):
        for nb in cutlass.range_constexpr(2):
            accs[q][nb].fill(0.0)
    for k2 in cutlass.range_constexpr(4):
        k = 2 * k2
        it = 64 * ph + p * 8 + k
        if cutlass.const_expr(k == 0 or k == 4):
            barrier_sync(barrier_id=BAR_GEMM, number_of_threads=32 * WG_NGW)
            S = it >> 2
            if S + 1 < WG_NSTAGE:
                wg_issue_stage4(S + 1, sB, tid, wfb_a, wfs_a, dbase, sb_elem)
            cute.arch.cp_async_commit_group()
        wg_hmma_pair(tiled_mma, accs, fA, fB, sB, it, k, lane)
    # publish the accumulators of this pass (rows g, g+8 x 3 groups x 2 n-blocks) to exchange buffer `buf`
    if np >= 1:
        if buf == 0:
            barrier_sync(barrier_id=BAR_EMPTY + 0, number_of_threads=WG_NTHR)
        else:
            barrier_sync(barrier_id=BAR_EMPTY + 1, number_of_threads=WG_NTHR)
    xb = sX.iterator + (buf * WG_NGW + w) * (12 * 128) + lane * 4
    for rs in cutlass.range_constexpr(2):
        for q in cutlass.range_constexpr(3):
            for nb in cutlass.range_constexpr(2):
                e4 = (rs * 3 + q) * 2 + nb
                cute.make_tensor(xb + e4 * 128, cute.make_layout((4,))).store(
                    acc_row(accs[q][nb], rs)
                )
    if buf == 0:
        barrier_arrive(barrier_id=BAR_FULL + 0, number_of_threads=WG_NTHR)
    else:
        barrier_arrive(barrier_id=BAR_FULL + 1, number_of_threads=WG_NTHR)


WG_NPART = 25  # grad_wigner partial slots per row slot (phase 1 needs 25, phase 0 needs 10)
PH_COLBASE = (0, 10)  # first grad_wigner column of each phase
PH_NCOL = (10, 25)  # grad_wigner columns produced by each phase


@cute.jit
def wg_tail_unit(
    ph: cutlass.Constexpr,
    l: cutlass.Constexpr,  # noqa: E741 - Angular degree follows the Wigner table and traced signature notation.
    j: cutlass.Constexpr,
    row: Int32,
    gy,
    xr,
    cwall0,
    cwall1,
    sPart,
    pbase: Int32,
    nidx,
    all_same,
    all_distinct,
    sT,
    tb: Int32,
    chunk: Int32,
    valid,
    rr: Int32,
    w4: Int32,
    lane: Int32,
    g: Int32,
    t: Int32,
    gx_a: Int64,
):
    # one tail unit: x-row j of l-block l for row slot `row` (rows g / g+8 of this warp's 16 edges)
    # grad_wigner partials stay per lane in sPart across the whole phase (no per-unit shuffles / RMW);
    # they are quad-reduced once per phase and stored straight to global.
    ncomp = L_NCOMP[l]
    lb = L_LB[l]
    cbase = L_CBASE[l]
    c0 = PH_CBASE[ph][l]
    xi = lb + j - PH_XR0[ph]
    fm = Float32(1.0) if valid else Float32(0.0)
    cw = cute.make_rmem_tensor((5,), Float32)
    prev = cute.make_rmem_tensor((5,), Float32)
    part = cute.make_rmem_tensor((5,), Float32)
    for i in cutlass.range_constexpr(ncomp):
        ent = cbase + i * ncomp + j - PH_COLBASE[ph]
        cw[i] = cwall1[ent] if row == 1 else cwall0[ent]
        prev[i] = sPart[pbase + ent * 32]
        part[i] = Float32(0.0)
    sw = (g & 1) * 16
    tr = sT.iterator + tb + g * WG_TR_STRIDE
    for nb in cutlass.range_constexpr(2):
        xj = xr[xi, nb, None].load()
        dxj = cute.full((4,), 0.0, Float32)
        for i in cutlass.range_constexpr(ncomp):
            gyi = gy[c0 + i, nb, None].load()
            dxj = dxj + gyi * cw[i]
            pi = cute.fma(gyi[0], xj[0], part[i])
            pi = cute.fma(gyi[1], xj[1], pi)
            pi = cute.fma(gyi[2], xj[2], pi)
            part[i] = cute.fma(gyi[3], xj[3], pi)
        cute.make_tensor(tr + ((nb * 16 + 4 * t) ^ sw), cute.make_layout((4,))).store(dxj * fm)
    for i in cutlass.range_constexpr(ncomp):
        ent = cbase + i * ncomp + j - PH_COLBASE[ph]
        sPart[pbase + ent * 32] = prev[i] + part[i]
    # transpose read-back: lane = channel; all 8 row values are loaded first, then same-node runs are merged
    cute.arch.sync_warp()
    rowoff = (lb + j) * 128 + chunk * 32 + lane
    trw = sT.iterator + tb
    vals = cute.make_rmem_tensor((8,), Float32)
    for r in cutlass.range_constexpr(8):
        vals[r] = trw[r * WG_TR_STRIDE + (lane ^ ((r & 1) * 16))]
    gxo = gx_a + Int64(rowoff) * 4
    if all_same:
        acc = vals[0]
        for r in cutlass.range_constexpr(1, 8):
            acc = acc + vals[r]
        red_f32(gxo + Int64(nidx[0]) * (1152 * 4), acc)
    elif all_distinct:
        for r in cutlass.range_constexpr(8):
            red_f32(gxo + Int64(nidx[r]) * (1152 * 4), vals[r])
    else:
        acc = vals[0]
        cur = nidx[0]
        for r in cutlass.range_constexpr(1, 8):
            n = nidx[r]
            if n == cur:
                acc = acc + vals[r]
            else:
                red_f32(gxo + Int64(cur) * (1152 * 4), acc)
                acc = vals[r]
                cur = n
        red_f32(gxo + Int64(cur) * (1152 * 4), acc)
    # no trailing warp sync: the next unit writes the other scratch half; this half is next written two
    # units later, after every lane has passed the next unit's warp sync (and hence finished reading here)


@cute.jit
def wg_part_zero(sPart, w4: Int32, lane: Int32):
    # zero this warp's per-lane grad_wigner partial slots (both row slots) for a new phase
    base = w4 * (2 * WG_NPART * 32) + lane
    for i in cutlass.range_constexpr(2 * WG_NPART):
        sPart[base + i * 32] = Float32(0.0)


@cute.jit
def wg_part_flush(
    ph: cutlass.Constexpr,
    sPart,
    w4: Int32,
    lane: Int32,
    t: Int32,
    r0: Int32,
    r1: Int32,
    v0,
    v1,
    e_base: Int32,
    gw_a: Int64,
):
    # quad-reduce the per-lane partials of this phase and store the finished grad_wigner columns
    for row in cutlass.range_constexpr(2):
        rr = r1 if row == 1 else r0
        valid = v1 if row == 1 else v0
        pbase = ((w4 * 2 + row) * WG_NPART) * 32 + lane
        gbase = gw_a + (Int64(e_base) + rr) * (35 * 4) + PH_COLBASE[ph] * 4
        for ent in cutlass.range_constexpr(PH_NCOL[ph]):
            v = quad_sum(sPart[pbase + ent * 32])
            if (t == 0) and valid:
                pg = cute.make_ptr(
                    Float32, gbase + ent * 4, cutlass.AddressSpace.gmem, assumed_align=4
                )
                pg.store(v)


@cute.jit
def wg_tail_pass(
    ph: cutlass.Constexpr,
    p: Int32,
    np: Int32,
    gy,
    gyB,
    xr,
    cwall0,
    cwall1,
    nidx,
    sX,
    sPart,
    sT,
    sIdx,
    v0,
    v1,
    r0: Int32,
    r1: Int32,
    src0: Int32,
    tgt0: Int32,
    src1: Int32,
    tgt1: Int32,
    rb0: Int64,
    rb1: Int64,
    rb2: Int64,
    rc0: Int64,
    rc1: Int64,
    rc2: Int64,
    bias_a: Int64,
    xf_a: Int64,
    gx_a: Int64,
    w4: Int32,
    lane: Int32,
    g: Int32,
    t: Int32,
):
    buf = Int32(0)
    side = p & 1
    chunk = p >> 1
    comps = PH_COMPS[ph]
    units = PH_UNITS[ph]
    node0 = tgt0 if side == 1 else src0
    node1 = tgt1 if side == 1 else src1
    # gathers that do not depend on the radial: gm components of both row slots, x rows of row slot 0
    for ci in cutlass.range_constexpr(len(comps)):
        baseA = (rb0, rb1, rb2)[comps[ci][0]]
        baseB = (rc0, rc1, rc2)[comps[ci][0]]
        for nb in cutlass.range_constexpr(2):
            gy[ci, nb, None] = ld4_stream(
                baseA, comps[ci][1] + side * 128 + chunk * 32 + nb * 16 + 4 * t
            )
            gyB[ci, nb, None] = ld4_stream(
                baseB, comps[ci][1] + side * 128 + chunk * 32 + nb * 16 + 4 * t
            )
    for xi in cutlass.range_constexpr(PH_NXR[ph]):
        xo = Int64(node0) * 1152 + (PH_XR0[ph] + xi) * 128 + chunk * 32 + 4 * t
        xr[xi, 0, None] = ld4_reuse(xf_a, xo)
        xr[xi, 1, None] = ld4_reuse(xf_a, xo + 16)
    # radial accumulators of this pass from the GEMM warps, plus the FP32 bias
    if buf == 0:
        barrier_sync(barrier_id=BAR_FULL + 0, number_of_threads=WG_NTHR)
    else:
        barrier_sync(barrier_id=BAR_FULL + 1, number_of_threads=WG_NTHR)
    xbp = sX.iterator + (buf * WG_NGW + w4) * (12 * 128) + lane * 4
    # Consume each radial vector immediately, keeping only one live bias/value pair.
    for q in cutlass.range_constexpr(3):
        grp = 2 * PH_PAIRS[ph][q] + side
        for nb in cutlass.range_constexpr(2):
            b4 = ld4(bias_a, grp * 128 + chunk * 32 + nb * 16 + 4 * t)
            for rs in cutlass.range_constexpr(2):
                e4 = (rs * 3 + q) * 2 + nb
                value = cute.make_tensor(xbp + e4 * 128, cute.make_layout((4,))).load() + b4
                for ci in cutlass.range_constexpr(len(comps)):
                    if cutlass.const_expr(comps[ci][2] == q):
                        if cutlass.const_expr(rs == 0):
                            gy[ci, nb, None] = gy[ci, nb, None].load() * value
                        else:
                            gyB[ci, nb, None] = gyB[ci, nb, None].load() * value
    if buf == 0:
        barrier_arrive(barrier_id=BAR_EMPTY + 0, number_of_threads=WG_NTHR)
    else:
        barrier_arrive(barrier_id=BAR_EMPTY + 1, number_of_threads=WG_NTHR)
    for row in cutlass.range(2):
        valid = v1 if row == 1 else v0
        rr = r1 if row == 1 else r0
        if row == 1:
            for ci in cutlass.range_constexpr(len(comps)):
                for nb in cutlass.range_constexpr(2):
                    gy[ci, nb, None] = gyB[ci, nb, None].load()
        pbase = ((w4 * 2 + row) * WG_NPART) * 32 + lane
        ib = side * WG_TILE + w4 * 16 + row * 8
        for r in cutlass.range_constexpr(8):
            nidx[r] = sIdx[ib + r]
        all_same = nidx[1] == nidx[0]
        all_distinct = nidx[1] != nidx[0]
        for r in cutlass.range_constexpr(2, 8):
            all_same = all_same & (nidx[r] == nidx[0])
            all_distinct = all_distinct & (nidx[r] != nidx[r - 1])
        nu = len(units)
        for u in cutlass.range_constexpr(nu):
            l, j = units[u]  # noqa: E741 - Angular degree follows the Wigner table and traced signature notation.
            # scratch half alternates over the pass's 2*nu units (2*nu-1 is odd, so passes never collide)
            tb = w4 * (2 * WG_TR_WARP) + ((row * nu + u) & 1) * WG_TR_WARP
            wg_tail_unit(
                ph,
                l,
                j,
                row,
                gy,
                xr,
                cwall0,
                cwall1,
                sPart,
                pbase,
                nidx,
                all_same,
                all_distinct,
                sT,
                tb,
                chunk,
                valid,
                rr,
                w4,
                lane,
                g,
                t,
                gx_a,
            )
            if row == 0:
                # the same x row for row slot 1, consumed one row slot later
                xi = L_LB[l] + j - PH_XR0[ph]
                xo = Int64(node1) * 1152 + (L_LB[l] + j) * 128 + chunk * 32 + 4 * t
                xr[xi, 0, None] = ld4_reuse(xf_a, xo)
                xr[xi, 1, None] = ld4_reuse(xf_a, xo + 16)


@cute.kernel
def _wigner_gradient_kernel(
    gm0_a: Int64,
    gm1_a: Int64,
    gm2_a: Int64,
    src_a: Int64,
    wfb_a: Int64,
    wfs_a: Int64,
    bias_a: Int64,
    wig_a: Int64,
    xf_a: Int64,
    eidx_a: Int64,
    gx_a: Int64,
    gw_a: Int64,
    E: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    w = tid // 32
    lane = tid % 32
    g = lane // 4
    t = lane % 4
    e_base = bid * WG_TILE

    op = warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
    tiled_mma = cute.make_tiled_mma(op, cute.make_layout((1, 1, 1)), permutation_mnk=(16, 16, 16))

    smem = cutlass.memory.SmemAllocator()
    sB = smem.allocate_tensor(
        BFloat16, cute.make_layout((WG_NST * WG_SB_STAGE,)), byte_alignment=128
    )
    sX = smem.allocate_tensor(Float32, cute.make_layout((WG_XCH,)), byte_alignment=128)
    sPart = smem.allocate_tensor(
        Float32, cute.make_layout((WG_NGW * 2 * WG_NPART * 32,)), byte_alignment=16
    )
    sT = smem.allocate_tensor(
        Float32, cute.make_layout((WG_NGW * 2 * WG_TR_WARP,)), byte_alignment=16
    )
    sIdx = smem.allocate_tensor(Int32, cute.make_layout((2 * WG_TILE,)), byte_alignment=16)

    if tid < WG_TILE:
        ec = e_base + tid
        if ec > E - 1:
            ec = E - 1
        pi = cute.make_ptr(Int32, eidx_a, cutlass.AddressSpace.gmem, assumed_align=4)
        sIdx[tid] = Int32(pi[Int64(ec)])
        sIdx[WG_TILE + tid] = Int32(pi[Int64(E) + ec])
    # per-thread weight-fetch constants: chunk c8 of row r16 (+16 per odd slot), destination chunk swizzled by n&7
    c8 = tid & 7
    r16 = (tid >> 3) & 15
    dbase = r16 * 64 + (c8 ^ (r16 & 7)) * 8
    sb_elem = perm16(r16) * 128 + c8 * 8
    if w < WG_NGW:
        wg_issue_stage4(Int32(0), sB, tid, wfb_a, wfs_a, dbase, sb_elem)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()

    w4 = w & 3
    r0 = w4 * 16 + g
    r1 = r0 + 8
    e0 = e_base + r0
    e1 = e0 + 8
    v0 = e0 < E
    v1 = e1 < E
    ec0 = e0
    if ec0 > E - 1:
        ec0 = E - 1
    ec1 = e1
    if ec1 > E - 1:
        ec1 = E - 1
    src0 = sIdx[r0]
    tgt0 = sIdx[WG_TILE + r0]
    src1 = sIdx[r1]
    tgt1 = sIdx[WG_TILE + r1]
    rb0 = gm0_a + Int64(ec0) * (768 * F32B)
    rb1 = gm1_a + Int64(ec0) * (1024 * F32B)
    rb2 = gm2_a + Int64(ec0) * (512 * F32B)
    rc0 = gm0_a + Int64(ec1) * (768 * F32B)
    rc1 = gm1_a + Int64(ec1) * (1024 * F32B)
    rc2 = gm2_a + Int64(ec1) * (512 * F32B)

    if w < WG_NGW:
        # ---------------- GEMM warps ----------------
        accs = tuple(
            tuple(
                cute.make_rmem_tensor(cute.make_layout(((2, 2), 1, 2)), Float32) for _ in range(2)
            )
            for _ in range(3)
        )
        fA = tuple(
            tuple(
                cute.make_rmem_tensor(cute.make_layout(((2, 2, 2), 1, 1)), BFloat16)
                for _ in range(3)
            )
            for _ in range(8)
        )
        fB = tuple(
            tuple(
                tuple(
                    cute.make_rmem_tensor(cute.make_layout(((2, 2), 2, 1)), BFloat16)
                    for _ in range(3)
                )
                for _ in range(2)
            )
            for _ in range(2)
        )
        for k in cutlass.range_constexpr(8):
            a0 = wg_load_source(src_a, Int64(ec0) * CH + k * 16 + 2 * t)
            a1 = wg_load_source(src_a, Int64(ec1) * CH + k * 16 + 2 * t)
            if not v0:
                a0 = cute.full((4,), 0.0, Float32)
            if not v1:
                a1 = cute.full((4,), 0.0, Float32)
            q00, q10, q20 = split_fp32_vector(a0)
            q01, q11, q21 = split_fp32_vector(a1)
            set_afrag(fA[k][0], q00, q01)
            set_afrag(fA[k][1], q10, q11)
            set_afrag(fA[k][2], q20, q21)
        # fragments of step 0 (ring slot 0 was awaited by every GEMM thread before the CTA barrier)
        for pl in cutlass.range_constexpr(3):
            wg_load_bplane(fB[0], sB, Int32(0), 0, 0, pl, lane)
            wg_load_bplane(fB[1], sB, Int32(0), 0, 1, pl, lane)
        for ph in cutlass.range_constexpr(2):
            for p in cutlass.range(8):
                wg_gemm_pass(
                    ph,
                    p,
                    ph * 8 + p,
                    tiled_mma,
                    accs,
                    fA,
                    fB,
                    sB,
                    sX,
                    wfb_a,
                    wfs_a,
                    dbase,
                    sb_elem,
                    tid,
                    w,
                    lane,
                    g,
                    t,
                    r0,
                    r1,
                )
        cute.arch.cp_async_wait_group(0)
    else:
        # ---------------- tail warps ----------------
        gy = cute.make_rmem_tensor((5, 2, 4), Float32)
        gyB = cute.make_rmem_tensor((5, 2, 4), Float32)
        xr = cute.make_rmem_tensor((5, 2, 4), Float32)
        nidx = cute.make_rmem_tensor((8,), Int32)
        cwall0 = cute.make_rmem_tensor((WG_NPART,), Float32)
        cwall1 = cute.make_rmem_tensor((WG_NPART,), Float32)
        for ph in cutlass.range_constexpr(2):
            # both row slots' Wigner coefficients of this phase stay in registers across its eight passes
            for ent in cutlass.range_constexpr(PH_NCOL[ph]):
                cv0 = Float32(0.0)
                cv1 = Float32(0.0)
                if v0:
                    cv0 = ld1(wig_a, Int64(e0) * 35 + PH_COLBASE[ph] + ent)
                if v1:
                    cv1 = ld1(wig_a, Int64(e1) * 35 + PH_COLBASE[ph] + ent)
                cwall0[ent] = cv0
                cwall1[ent] = cv1
            wg_part_zero(sPart, w4, lane)
            for p in cutlass.range(8):
                wg_tail_pass(
                    ph,
                    p,
                    ph * 8 + p,
                    gy,
                    gyB,
                    xr,
                    cwall0,
                    cwall1,
                    nidx,
                    sX,
                    sPart,
                    sT,
                    sIdx,
                    v0,
                    v1,
                    r0,
                    r1,
                    src0,
                    tgt0,
                    src1,
                    tgt1,
                    rb0,
                    rb1,
                    rb2,
                    rc0,
                    rc1,
                    rc2,
                    bias_a,
                    xf_a,
                    gx_a,
                    w4,
                    lane,
                    g,
                    t,
                )
            # finished grad_wigner columns of this phase -> global (per lane slots, quad-reduced)
            wg_part_flush(ph, sPart, w4, lane, t, r0, r1, v0, v1, e_base, gw_a)


DX_SMEM = (
    NST * DX_SB_STAGE * 2 + 2 * DX_TILE * 4 + DX_NXB * DX_XSTEP * 2 + DX_TILE * DX_WST * 4 + 256
)
WG_SMEM = (
    WG_NST * WG_SB_STAGE * 2
    + WG_XCH * 4
    + WG_NGW * 2 * WG_NPART * 32 * 4
    + WG_NGW * 2 * WG_TR_WARP * 4
    + 2 * WG_TILE * 4
    + 512
)  # = 133120 B: fits the 132 KB carveout (60 KB L1)


@cute.jit
def launch_source_gradient(
    gm0_a: Int64,
    gm1_a: Int64,
    gm2_a: Int64,
    wig_a: Int64,
    xf_a: Int64,
    eidx_a: Int64,
    wbb_a: Int64,
    wbs_a: Int64,
    gs_a: Int64,
    E: Int32,
    ntiles: Int32,
    stream: cuda.CUstream,
):
    _source_gradient_kernel(gm0_a, gm1_a, gm2_a, wig_a, xf_a, eidx_a, wbb_a, wbs_a, gs_a, E).launch(
        grid=(ntiles, 1, 1),
        block=(2 * DX_NTHR, 1, 1),
        smem=DX_SMEM,
        min_blocks_per_mp=1,
        stream=stream,
    )


@cute.jit
def launch_wigner_gradient(
    gm0_a: Int64,
    gm1_a: Int64,
    gm2_a: Int64,
    src_a: Int64,
    wfb_a: Int64,
    wfs_a: Int64,
    bias_a: Int64,
    wig_a: Int64,
    xf_a: Int64,
    eidx_a: Int64,
    gx_a: Int64,
    gw_a: Int64,
    E: Int32,
    ntiles: Int32,
    stream: cuda.CUstream,
):
    _wigner_gradient_kernel(
        gm0_a,
        gm1_a,
        gm2_a,
        src_a,
        wfb_a,
        wfs_a,
        bias_a,
        wig_a,
        xf_a,
        eidx_a,
        gx_a,
        gw_a,
        E,
    ).launch(grid=(ntiles, 1, 1), block=(WG_NTHR, 1, 1), smem=WG_SMEM, stream=stream)
