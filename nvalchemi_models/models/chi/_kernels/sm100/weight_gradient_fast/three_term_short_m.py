# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Training weight gradient y (M, N) = A^T B (CuTe DSL), BOTH fp32 operands split ON CHIP in the operand load.
#
#   A[i, j] = a[a_off + i a_ld + j] (R x M), B[i, j] = b[b_off + i b_ld + j] (R x N), flat fp32 buffers read in place.
#   x3s: a = ah + al, b = bh + bl (RNE bf16 pieces), per 16 k THREE bf16 x bf16 -> fp32 tcgen05 products
#                  ah.bl, ah.bh, al.bh (lo x lo dropped).
#
# Persistent warp-specialised 2-CTA tcgen05 engine (UMMA 256 x 256 x 16, cta_group 2). Both operands are MN-major (A = a^T: M contiguous; B = b^T: N
# contiguous) and stream as fp32 32 x 32 SWIZZLE_128B TMA boxes; the split warps turn every 128 x 32 fp32 stage of A
# and of this CTA's B half into MN-major bf16 UMMA pieces (RNE: hi = rn(x), mid = rn(x - hi), lo = rn(x - hi - mid)).
# The B fp32 tile of a 4-CTA cluster's two pairs is shared by TMA multicast (each same-rank CTA loads half of it);
# both CTAs release it to each other's B_EMPTY barrier (remote arrive inside the cluster).
# Partials of 128 k (4 x 32-k stages) accumulate in one of two TMEM slots and are promoted into a 128-register fp32
# main accumulator per thread (RN adds). The K tail (R not a multiple of 32) is zero-filled by the TMA unit (the
# descriptors carry the true R); odd bases: the TMA maps start at the 16-byte aligned element below the view and the
# column coordinate is shifted by the remainder (AS / BS), so no element outside the logical views is ever loaded.
#
# Warp roles per CTA (x3s TS engine, 640 threads): 0-7 promotion + epilogue, 8-11 A split (+ part of B half 1),
# 12 to 15 B split, 16 TMA, 17 MMA (leader), 18 and 19 idle. The B pieces of the two MMA halves have their own full / empty
# barriers: half 0 of stage s + 2 is refilled as soon as half 0 of stage s has been consumed.
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
U32 = cutlass.Uint32

W_BM = 128  # A rows (and B columns) per CTA
W_BN = 256  # output columns per CTA pair
W_BKL = 64  # k per load / split stage (x3s TS engine: four k16 MMA blocks per stage)
W_BKB = 64
S_A = 2  # default fp32 stages (layout helper default)
EPI_WARPS = 8
SPL_WARP0 = 8  # split warps 8 .. 8 + SPLW - 1, then the TMA producer (A and B) and the MMA issuer
SPL_NB = 2  # k iterations (4-element M vectors) of A and of B per split batch
NTHR = 512  # 16 warps: 0-7 promotion / epilogue, 8-11 split, 12 TMA producer (A and B), 13 MMA, 14-15 idle
W_EPI = 16
W_EPI_ROWS = 32
W_BOX = 2 * W_EPI
EPI_NB = 1
GROUP_M = 6
CL = 4
ACC_BAR_INIT = 6
ACC_BAR = 7
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_LAST = 0x14F0000000000000
# (A piece, B piece) per MMA of a 16-k block, consecutive terms sharing an operand
TERMS = {
    3: (
        (0, 2),
        (0, 0),
        (0, 1),
        (1, 1),
        (1, 0),
        (2, 0),
    ),  # six exact pieces: hi.lo, hi.hi, hi.mid, mid.mid, mid.hi, lo.hi
    2: ((0, 1), (0, 0), (1, 0)),
}  # three pieces: ah.bl, ah.bh, al.bh


def _w_v4(dtype, rows: int, nthr: int):
    """nthr-thread tiler of an MN-major (rows, k) block in 4-element vectors along the contiguous M mode: a warp
    covers 128 consecutive rows of one k column (128-bit fp32 reads of one SWIZZLE_128B atom row per quarter warp,
    64-bit bf16 writes of one MN-major UMMA atom row per half warp: bank-conflict free)."""
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=4 * dtype.width
    )
    tm = rows // 4
    return cute.make_tiled_copy_tv(
        atom, cute.make_layout((tm, nthr // tm), stride=(1, tm)), cute.make_layout((4, 1))
    )


@cute.jit
def _split_np(
    src: cute.Tensor,
    d0: cute.Tensor,
    d1: cute.Tensor,
    d2: cute.Tensor,
    r4: cute.Tensor,
    b4: cute.Tensor,
    u4: cute.Tensor,
    NP: cutlass.Constexpr,
):
    """fp32 smem -> NP bf16 pieces (RNE, packed conversions): hi = rn(x), mid = rn(x - hi), lo = rn(x - hi - mid)
    (NP = 3) / hi, lo = rn(x - hi) (NP = 2). The fp32 value of a packed bf16 pair is unpacked with integer ops."""
    bu = cute.recast_tensor(b4, U32)
    uf = cute.recast_tensor(u4, F32)
    for m in cutlass.range_constexpr(cute.size(src.shape[1])):
        for k in cutlass.range_constexpr(cute.size(src.shape[2])):
            cute.autovec_copy(src[None, m, k], r4)
            x = r4.load()
            b4.store(x.to(BF16))
            cute.autovec_copy(b4, d0[None, m, k])
            for i in cutlass.range_constexpr(2):
                w = bu[i]
                u4[2 * i] = w << 16
                u4[2 * i + 1] = w & U32(0xFFFF0000)
            r = x - uf.load()
            b4.store(r.to(BF16))
            cute.autovec_copy(b4, d1[None, m, k])
            if cutlass.const_expr(NP == 3):
                for i in cutlass.range_constexpr(2):
                    w = bu[i]
                    u4[2 * i] = w << 16
                    u4[2 * i + 1] = w & U32(0xFFFF0000)
                lo = r - uf.load()
                b4.store(lo.to(BF16))
                cute.autovec_copy(b4, d2[None, m, k])


@cute.jit
def _unpack_bf16(b4: cute.Tensor, u4: cute.Tensor):
    """u4 (viewed as fp32) = the exact fp32 values of the 4 bf16 in b4 (integer unpacking of the packed pairs)."""
    bu = cute.recast_tensor(b4, U32)
    for i in cutlass.range_constexpr(2):
        w = bu[i]
        u4[2 * i] = w << 16
        u4[2 * i + 1] = w & U32(0xFFFF0000)


@cute.jit
def _split_batch(
    sa: cute.Tensor,
    sb: cute.Tensor,
    a0: cute.Tensor,
    a1: cute.Tensor,
    a2: cute.Tensor,
    b0: cute.Tensor,
    b1: cute.Tensor,
    b2: cute.Tensor,
    k0: cutlass.Constexpr,
    NB: cutlass.Constexpr,
    NP: cutlass.Constexpr,
):
    """Split NB 4-element M vectors of A and NB of B (k iterations k0 .. k0 + NB - 1 of this thread's partition) in
    one batch: all 2 NB fp32 vectors are loaded first (independent LDS in flight), then each is converted and its
    pieces stored -- _split_np's arithmetic (RNE packed conversions, exact integer unpacking, exact residuals) with
    the loads no longer serialised behind the stores. Every temporary is its own 4-element register tensor."""
    xs = []
    for kk in cutlass.range_constexpr(NB):
        ta = cute.make_rmem_tensor(cute.make_layout(4), F32)
        cute.autovec_copy(sa[None, 0, k0 + kk], ta)
        tb = cute.make_rmem_tensor(cute.make_layout(4), F32)
        cute.autovec_copy(sb[None, 0, k0 + kk], tb)
        xs.append((ta, a0, a1, a2, k0 + kk))
        xs.append((tb, b0, b1, b2, k0 + kk))
    for v in cutlass.range_constexpr(2 * NB):
        tx, d0, d1, d2, kc = xs[v]
        x = tx.load()
        h4 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
        h4.store(x.to(BF16))
        cute.autovec_copy(h4, d0[None, 0, kc])
        u4 = cute.make_rmem_tensor(cute.make_layout(4), U32)
        _unpack_bf16(h4, u4)
        r = x - cute.recast_tensor(u4, F32).load()
        l4 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
        l4.store(r.to(BF16))
        cute.autovec_copy(l4, d1[None, 0, kc])
        if cutlass.const_expr(NP == 3):
            w4 = cute.make_rmem_tensor(cute.make_layout(4), U32)
            _unpack_bf16(l4, w4)
            r2 = r - cute.recast_tensor(w4, F32).load()
            m4 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
            m4.store(r2.to(BF16))
            cute.autovec_copy(m4, d2[None, 0, kc])


@cute.jit
def _split_half(
    src: cute.Tensor, d0: cute.Tensor, d1: cute.Tensor, k0: cutlass.Constexpr, NB: cutlass.Constexpr
):
    """x3s B pieces of NB 4-element vectors of ONE MMA half (k iterations k0 .. k0 + NB - 1): _split_batch's
    arithmetic (all NB fp32 vectors loaded first, then hi = rn(x), lo = rn(x - hi) per vector)."""
    xs = []
    for kk in cutlass.range_constexpr(NB):
        t = cute.make_rmem_tensor(cute.make_layout(4), F32)
        cute.autovec_copy(src[None, 0, k0 + kk], t)
        xs.append(t)
    for kk in cutlass.range_constexpr(NB):
        x = xs[kk].load()
        h4 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
        h4.store(x.to(BF16))
        cute.autovec_copy(h4, d0[None, 0, k0 + kk])
        u4 = cute.make_rmem_tensor(cute.make_layout(4), U32)
        _unpack_bf16(h4, u4)
        r = x - cute.recast_tensor(u4, F32).load()
        l4 = cute.make_rmem_tensor(cute.make_layout(4), BF16)
        l4.store(r.to(BF16))
        cute.autovec_copy(l4, d1[None, 0, k0 + kk])


def _w_f32_mn_layout(staged: bool, nst: int = S_A):
    """MN-major fp32 A stage: 32 x 32 SWIZZLE_128B atoms (128-byte k rows of 32 m), 4 atoms along M -- each atom
    is one TMA box of the M-contiguous dY."""
    atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.MN_SW128, F32)
    if staged:
        lay = cute.tile_to_shape(atom, (W_BM, W_BKL, nst), (1, 0, 2))
        return cute.coalesce(lay, target_profile=(1, 1, 1))
    lay = cute.tile_to_shape(atom, (W_BM, W_BKL), (1, 0))
    return cute.coalesce(lay, target_profile=(1, 1))


@cute.jit
def _ldg_stage(mX: cute.Tensor, sh, row0, k0, dst: cute.Tensor, lane):
    """Odd-base fallback of one TMA stage (a TMA box must start 16-byte aligned): dst (W_BM x W_BKL fp32, swizzled)
    = X[row0 + m, k0 + k] of the logical view (columns sh + m of the 16-byte aligned map), zero past the logical extent
    (M / N) or past the chunk's true rows -- only elements inside the logical view are ever read."""
    mx = mX.shape[0] - sh
    kx = mX.shape[1]
    for kg in cutlass.range(W_BKL // 4):
        for kk in cutlass.range_constexpr(4):
            for mc in cutlass.range_constexpr(W_BM // 32):
                m = mc * 32 + lane
                k = kg * 4 + kk
                v = F32(0.0)
                if ((row0 + m) < mx) and ((k0 + k) < kx):
                    v = mX[sh + row0 + m, k0 + k]
                dst[m, k] = v


@cute.jit
def _w_load_yold2(pbase, j: cutlass.Constexpr, rowok, ncols, dst: cute.Tensor):
    """dst = y[row, col0 + j W_BOX : + W_EPI] from the tile's precomputed base pointer (immediate box offsets: no
    per-box address registers); skipped past M (rowok) or past N (j W_BOX < ncols; N % 128 == 0 keeps halves whole)."""
    if rowok and ((j * W_BOX) < ncols):
        pc = cute.make_ptr(F32, pbase + j * W_BOX * 4, cute.AddressSpace.gmem, assumed_align=16)
        cute.autovec_copy(cute.make_tensor(pc, cute.make_layout(W_EPI)), dst)


def _w_epi_layout(nbuf: int):
    """fp32 epilogue staging boxes (32 rows x W_BOX columns, 128-byte rows) x nbuf, 128-byte swizzle (16-byte chunk ^=
    row & 7): the 32 lanes' 64-byte row halves are written bank-conflict free and the box is a SWIZZLE_128B TMA store
    source."""
    atom = cute.make_layout((W_EPI_ROWS, W_BOX), stride=(W_BOX, 1))
    if nbuf == 0:
        return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, atom)
    return cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3),
        0,
        cute.make_layout((W_EPI_ROWS, W_BOX, nbuf), stride=(W_BOX, 1, W_EPI_ROWS * W_BOX)),
    )


@cute.jit
def _w_store_tma(
    tma_c: cute.CopyAtom,
    mTC: cute.Tensor,
    sE: cute.Tensor,
    racc: cute.Tensor,
    quarter,
    lane,
    half,
    rblk,
    cblk,
    nch: cutlass.Constexpr,
    mC: cute.Tensor,
    ADD,
    yold: cute.Tensor,
):
    """Epilogue: the two warps of one TMEM lane quarter hold the two 16-column halves (half 0 / 1) of every 32-column
    block of their 32 rows; per block they fill one of the quarter's EPI_NB smem boxes (32 x W_BOX, used in turn) ->
    one TMA bulk store of full 128-byte rows (rows / columns past M / N clipped by the TMA unit). Lane 0 of the half-0
    warp owns the bulk groups and waits until the box it is about to refill has been read; a 64-thread named barrier
    per quarter (ids 1-4) orders the refill after that wait and the store after both halves are written.
    ADD == 1 (second reduction chunk): y already holds the first chunk's output y_0; this thread's 16 values of block
    j are added as y_0 + y_1 (one fp32 round-to-nearest add) before staging. y_0 of block j + 1 is loaded while block
    j is stored (two register buffers), so the global-load latency hides behind the store round trip."""
    row = rblk * W_EPI_ROWS + lane
    col0 = cblk * W_BOX + half * W_EPI
    ldc = cute.crd2idx((1, 0), mC.layout)
    pbase = (
        mC.iterator.toint() + (cutlass.Int64(row) * ldc + col0) * 4
    )  # this thread's row in y, first block
    rowok = row < mC.shape[0]
    ncols = mC.shape[1] - col0
    if ADD == 1:
        _w_load_yold2(pbase, 0, rowok, ncols, yold[None, 0])
    for j in cutlass.range_constexpr(nch):
        b = quarter * EPI_NB + (j % EPI_NB)
        if ADD == 1:
            if cutlass.const_expr(j + 1 < nch):
                _w_load_yold2(pbase, j + 1, rowok, ncols, yold[None, (j + 1) % 2])
            for e in cutlass.range_constexpr(W_EPI):
                racc[e, j] = yold[e, j % 2] + racc[e, j]
        if half == 0:
            if lane == 0:
                cute.arch.cp_async_bulk_wait_group(EPI_NB - 1, read=True)
        cute.arch.barrier(barrier_id=1 + quarter, number_of_threads=64)
        dst = cute.local_tile(
            sE[None, None, b], (W_EPI_ROWS, W_EPI), (0, half)
        )  # this warp's 16 columns
        cute.autovec_copy(racc[None, j], dst[lane, None])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=1 + quarter, number_of_threads=64)
        if half == 0:
            if lane == 0:
                tCs, tCg = cpasync.tma_partition(
                    tma_c,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sE[None, None, b], 0, 2),
                    cute.group_modes(
                        cute.local_tile(mTC, (W_EPI_ROWS, W_BOX), (rblk, cblk + j)), 0, 2
                    ),
                )
                cute.copy(
                    tma_c, tCs, tCg, cache_policy=cutlass.Int64(L2_EVICT_FIRST)
                )  # output is not re-read
                cute.arch.cp_async_bulk_commit_group()


@cute.jit
def _w_store_ws_coalesced(
    ws_base, sE: cute.Tensor, racc: cute.Tensor, quarter, lane, half, row0, nch: cutlass.Constexpr
):
    """Tail workspace store through the quarter's 32x32 epilogue box. The two owner warps first stage their
    16-column halves by row, then remap the 64 threads to eight contiguous float4 vectors per row; this removes the
    1-KiB lane stride of the direct row-owned stores while preserving the workspace's row-major layout."""
    b = quarter * EPI_NB
    tid64 = half * 32 + lane
    v4 = cute.make_rmem_tensor(cute.make_layout(4), F32)
    for jj in cutlass.range_constexpr(nch):
        dst = cute.local_tile(sE[None, None, b], (W_EPI_ROWS, W_EPI), (0, half))
        cute.autovec_copy(racc[None, jj], dst[lane, None])
        cute.arch.fence_view_async_shared()
        cute.arch.barrier(barrier_id=1 + quarter, number_of_threads=64)
        for q in cutlass.range_constexpr(4):
            rr = 8 * q + tid64 // 8
            vc = tid64 % 8
            src = cute.local_tile(sE[None, None, b], (1, 4), (rr, vc))
            cute.autovec_copy(src[0, None], v4)
            pw = cute.make_ptr(
                F32,
                ws_base + (cutlass.Int64(row0 + rr) * W_BN + jj * W_BOX + 4 * vc) * 4,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            cute.autovec_copy(v4, cute.make_tensor(pw, cute.make_layout(4)))
        cute.arch.barrier(barrier_id=1 + quarter, number_of_threads=64)


def _tile_mn(t, mtp, ntn, tailf, narmax):
    """Raster. Narrow N (<= narmax column tiles): one 512-row band at a time, N fastest -- each A band is streamed
    once across all its column tiles. Wider N: GROUP_M bands per group, M fastest inside a group, and the column sweep
    alternates direction from group to group (serpentine: the B column tiles at a group boundary are reused). A final
    group whose full/tail boundary cuts a serpentine M column uses the narrow order for that group only.
    Arithmetic only (identical in every warp and CTA)."""
    nar = cutlass.min(narmax + 1 - cutlass.min(ntn, narmax + 1), 1)  # 1: narrow N, 0: wide
    gsz = GROUP_M - (GROUP_M - 1) * nar
    grp = t // (gsz * ntn)
    first = grp * gsz
    gm = cutlass.min(mtp - first, gsz)
    idx = t - grp * (gsz * ntn)
    n = idx // gm
    flip = (grp % 2) * (1 - nar)
    mp = first + idx % gm
    nb = n + flip * (ntn - 1 - 2 * n)
    ge8 = cutlass.min(cutlass.max(ntn - 7, 0), 1)
    ge9 = cutlass.min(cutlass.max(ntn - 8, 0), 1)
    is_n8 = ge8 - ge9
    split_idx = tailf - grp * (gsz * ntn)
    split_lo = cutlass.min(cutlass.max(split_idx, 0), 1)
    split_hi = cutlass.min(cutlass.max(gm * ntn - split_idx, 0), 1)
    split_misaligned = cutlass.min(cutlass.max(split_idx, 0) % gm, 1)
    narrow_split_group = is_n8 * split_lo * split_hi * split_misaligned
    mp_last = first + idx // ntn
    nb_last = idx % ntn
    return (
        mp * (1 - narrow_split_group) + mp_last * narrow_split_group,
        nb * (1 - narrow_split_group) + nb_last * narrow_split_group,
    )


KB_ALIGN = 1  # tail K-parts start / end on multiples of this many 64-k blocks (64 k)
KPB = W_BKB // W_BKL  # MMA blocks per B stage


@cute.jit
def _entry2(it, cid, ncl, n_full, two, NKL0, NKL1, S0, S1, RM, TAILF, mtp, ntn, narmax):
    """Work entry `it` of cluster `cid` of the FUSED two-chunk launch. Entries [0, n_full) are the cluster's full
    tiles t = cid + i ncl (t < TAILF), each as 1 + two consecutive entries (chunk 0, then chunk 1 of the same tile:
    chunk 1's epilogue adds the y_0 this CTA stored one entry earlier). Entry n_full + q is K-part P = cid + q ncl of
    the flat list [chunk 0: S0 RM parts][chunk 1: S1 RM parts] (within a chunk, K-part major: tail tile p % RM of the
    tail set [TAILF, T), K-part h = p // RM with the tile's 32-k block range kb0 = KB_ALIGN ((h nkl_c / KB_ALIGN) //
    S_c); parts running side by side share their K range of A and B in L2).
    Arithmetic only, identical in every CTA. Returns (mp, nb, kb0, nk, is_part, h, sidx, chunk)."""
    is_part = cutlass.min(cutlass.max(it - n_full + 1, 0), 1)
    itf = it * (1 - is_part)
    i_f = itf // (1 + two)
    ch_f = itf - i_f * (1 + two)
    t_f = cid + i_f * ncl
    P = (cid + (it - n_full) * ncl) * is_part
    n0 = cutlass.max(S0 * RM, 1)
    ch_p = cutlass.min(P // n0, 1)
    p = P - ch_p * S0 * RM
    S_c = cutlass.max(S0 * (1 - ch_p) + S1 * ch_p, 1)
    rmd = cutlass.max(RM, 1)
    h = (p // rmd) * is_part
    sidx = (p % rmd) * is_part
    ch = ch_f * (1 - is_part) + ch_p * is_part
    t = t_f * (1 - is_part) + (TAILF + sidx) * is_part
    nkl_c = NKL0 * (1 - ch) + NKL1 * ch
    nku = nkl_c // KB_ALIGN
    kb0 = ((h * nku) // S_c) * KB_ALIGN
    nk = nkl_c * (1 - is_part) + is_part * ((((h + 1) * nku) // S_c) * KB_ALIGN - kb0)
    mp, nb = _tile_mn(t, mtp, ntn, TAILF, narmax)
    return mp, nb, kb0, nk, is_part, h, sidx, ch


RED_ROWS = (
    4  # tail-tile rows per 256-thread reduce CTA (64 threads x 16 bytes cover one 256-column row)
)
MAXP_X3 = 12
MAXP_SHORT_M = 8


@cute.kernel
def x3s_tail_reduce_kernel(
    mWS0: cute.Tensor,
    mC: cute.Tensor,
    mtp: I32,
    ntn: I32,
    TAILT: I32,
    RM: I32,
    CLX: cutlass.Constexpr,
    SP: cutlass.Constexpr,
):
    """x3s fixed-order combine of the tail-set tiles, specialised on the K-part count SP (>= 1):
    y = ws[part 0] + ws[part 1] + ... + ws[part SP - 1] (fixed order).
    Exactly SP unpredicated 128-bit loads per thread (4 SP value registers instead of the generic kernel's 48: twice
    the resident CTAs). CTA = RED_ROWS rows of one tail tile; thread = one row x 4 columns. PDL-launched: waits for
    the producing grid before touching its data."""
    cute.arch.griddepcontrol_wait()
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    M = mC.shape[0]
    N = mC.shape[1]
    RB = (CLX * W_BM) // RED_ROWS  # reduce CTAs per tail tile
    s = bid // RB
    r = (bid % RB) * RED_ROWS + tid // (W_BN // 4)  # row in the tail tile
    cq = tid % (W_BN // 4)
    mp, nb = _tile_mn(TAILT + s, mtp, ntn, TAILT, 8)
    row = mp * (CLX * W_BM) + r
    col = nb * W_BN + cq * 4
    ldc = cute.crd2idx((1, 0), mC.layout)  # row stride of y (elements)
    wrow = (
        s * (CLX * W_BM) + r
    ) * W_BN + cq * 4  # element offset of this thread's 4 values in part 0
    wstep = RM * (CLX * W_BM) * W_BN  # elements between consecutive K-parts
    ws0_base = mWS0.iterator.toint()
    v = cute.make_rmem_tensor(cute.make_layout((4, SP)), F32)
    acc = cute.make_rmem_tensor(cute.make_layout(4), F32)
    if row < M:
        if col < N:
            for p in cutlass.range_constexpr(SP):
                pp = cute.make_ptr(
                    F32,
                    ws0_base + cutlass.Int64(wrow + p * wstep) * 4,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                cute.autovec_copy(cute.make_tensor(pp, cute.make_layout(4)), v[None, p])
            for e in cutlass.range_constexpr(4):
                acc[e] = v[e, 0]
            for p in cutlass.range_constexpr(1, SP):
                for e in cutlass.range_constexpr(4):
                    acc[e] = acc[e] + v[e, p]
            pc = cute.make_ptr(
                F32,
                mC.iterator.toint() + (cutlass.Int64(row) * ldc + col) * 4,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            cute.autovec_copy(acc, cute.make_tensor(pc, cute.make_layout(4)))


# ================================================================================================ x3s TS engine
# The x3s weight gradient runs on a TS variant of the engine: the split warps write this CTA's A pieces (ah, al) straight into
# TENSOR MEMORY (tcgen05.st, lane = this CTA's A row, column = a packed bf16 k pair) and the MMA reads A from TMEM;
# only the B pieces go through shared memory. Per 16 k this removes the A piece smem stores (8 KB) and the A
# operand smem reads of the three MMAs (12 KB) from the shared-memory budget (72 KB -> 52 KB per 16 k per CTA): the
# SS engine was shared-memory-bandwidth bound at ~2/3 of the tensor peak.
# TMEM (512 columns): three 128-column accumulator slots (cols 0, 128, 256) + the A piece ring (cols 384..511: S16
# stages x [k16 block 0: ah 8 | al 8][k16 block 1: ah 8 | al 8]). The 256-column tile is issued as two N = 128 MMA
# halves (B half h = smem B columns [64 h, 64 h + 64) of each CTA of the pair); promotion group g of half h uses
# slot (2 g + h) % 3, so the slot of (g, 0) is drained while (g, 1) and (g + 1, 0) run, and (g + 1, 1) reuses it.
TS_HALF = 128  # MMA N (two halves per W_BN = 256 tile)
TS_NSLOT = 3
TS_ABASE = TS_NSLOT * TS_HALF  # TMEM column of the A piece ring
TS_S16 = 2  # A-piece (TMEM) and B-piece (smem) stages (k64 each); 2 x 64 TMEM columns
TS_BH = 64  # B columns per CTA per MMA half
TERMS_TS = ((0, 0), (0, 1), (1, 0))  # (A piece, B piece): ah.bh, ah.bl, al.bh
TS_KBA = 6  # of the 8 per-thread B k iterations of MMA half 1, the last TS_KBA are split by the A split warps


@cute.jit
def _a_pieces(xa: cute.Tensor, q: cutlass.Constexpr, v16: cute.Tensor):
    """k16 block q of this thread's A row (xa: 32 fp32) -> v16 (16 x 32-bit TMEM columns): [0, 8) = ah pairs, [8, 16)
    = al pairs (element 2c in the low half). RNE packed conversions, exact integer unpacking, exact residual."""
    x = cute.make_rmem_tensor(cute.make_layout(16), F32)
    for k in cutlass.range_constexpr(16):
        x[k] = xa[16 * q + k]
    xv = x.load()
    h16 = cute.make_rmem_tensor(cute.make_layout(16), BF16)
    h16.store(xv.to(BF16))
    hu = cute.recast_tensor(h16, U32)
    u16 = cute.make_rmem_tensor(cute.make_layout(16), U32)
    for i in cutlass.range_constexpr(8):
        w = hu[i]
        u16[2 * i] = w << 16
        u16[2 * i + 1] = w & U32(0xFFFF0000)
    r = xv - cute.recast_tensor(u16, F32).load()
    l16 = cute.make_rmem_tensor(cute.make_layout(16), BF16)
    l16.store(r.to(BF16))
    lu = cute.recast_tensor(l16, U32)
    vu = cute.recast_tensor(v16, U32)
    for i in cutlass.range_constexpr(8):
        vu[i] = hu[i]
        vu[8 + i] = lu[i]


@cute.jit
def _ts_promote(
    tld: cute.TiledCopy,
    src: cute.Tensor,
    half,
    h: cutlass.Constexpr,
    vt: cute.Tensor,
    racc: cute.Tensor,
    zr,
):
    """racc += the 128-column TMEM partial of MMA half h: this warp's 16-column groups 2 j + half (j < 4), loaded as
    two 8-column chunks 4 j + 2 half + u. Slot column c of half h is tile column (c // 64) 128 + 64 h + c % 64, so
    group 2 j + half lands in 32-column block J = (j // 2) 4 + 2 h + j % 2, 16-column half `half` (the store layout
    of racc). One chunk in flight: the TMEM column of each chunk carries (xor of the previous chunk's 8 sums) & zr
    (zr = 0 at run time): a run-time-zero data dependency that orders the accumulator loads, one chunk after the other."""
    rb = cute.recast_tensor(racc, I32)
    dep = I32(0)
    nv = cute.size(vt)
    for j in cutlass.range_constexpr(4):
        J = (j // 2) * 4 + 2 * h + (j % 2)
        for u in cutlass.range_constexpr(2):
            sj = src[None, None, 4 * j + 2 * half + u]
            if cutlass.const_expr(j > 0 or u > 0):
                sj = cute.make_tensor(sj.iterator + dep, sj.layout)
            cute.copy(tld, sj, vt)
            cute.arch.fence_view_async_tmem_load()
            x = I32(0)
            for e in cutlass.range_constexpr(nv):
                racc[nv * u + e, J] = racc[nv * u + e, J] + vt[e]
                x = x ^ rb[nv * u + e, J]
            dep = x & zr


@cute.kernel
def ts_persist_kernel(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
    tiled_mma: cute.TiledMma,
    tiled_mma1: cute.TiledMma,
    tma_a: cute.CopyAtom,
    mTA: cute.Tensor,
    tma_b: cute.CopyAtom,
    mTB: cute.Tensor,
    v4f: cute.TiledCopy,
    v4h: cute.TiledCopy,
    fA_layout: cute.Layout,
    fB_layout: cute.ComposedLayout,
    sB_layout: cute.ComposedLayout,
    uB_layout: cute.ComposedLayout,
    tma_c: cute.CopyAtom,
    mTC: cute.Tensor,
    eS_layout: cute.ComposedLayout,
    mWS0: cute.Tensor,
    NKL0: I32,
    S0: I32,
    RM: I32,
    TAILF: I32,
    AS: I32,
    BS: I32,
    ZR: I32,
    PROMOTE: cutlass.Constexpr,
    NAR: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    S16: cutlass.Constexpr,
    USPL: cutlass.Constexpr,
    SPLW: cutlass.Constexpr,
    REG_EPI: cutlass.Constexpr,
    REG_SPL: cutlass.Constexpr,
    REG_BSP: cutlass.Constexpr,
    REG_DMA: cutlass.Constexpr,
    SNB: cutlass.Constexpr,
    CLX: cutlass.Constexpr,
):
    ASPL0 = SPL_WARP0  # A split warps (one per TMEM lane quarter)
    BSPL0 = SPL_WARP0 + SPLW  # B split warps
    TMA_WARP = SPL_WARP0 + 2 * SPLW
    MMA_WARP = TMA_WARP + 1
    tid, _, _ = cute.arch.thread_idx()
    wi = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    bx, _, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    csz, _, _ = cute.arch.block_in_cluster_dim()  # 4 (preferred) or 2 (fallback)
    csz = cute.arch.make_warp_uniform(csz)
    crank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    rank = crank % 2  # rank in the 2-CTA MMA pair: 0 = leader (MMA issuer), 1 = peer
    pr = (bx // 2) % (CLX // 2)  # pair index in the group (M direction; 0 when CLX = 2)
    lead = crank - rank
    pmask = 3 << lead
    amis = cutlass.min(AS, 1)  # 1: odd A base -> predicated global loads instead of TMA
    bmis = cutlass.min(BS, 1)
    shared_b = (csz // 4) * (
        1 - bmis
    )  # 1: the two pairs share the B tile by multicast (4-CTA cluster, TMA path)
    b_mcast_mask = cutlass.Int16(
        (1 << rank) | (shared_b << (rank + 2))
    )  # same-rank CTAs of the cluster
    bpeer = (crank + 2) % 4  # the same-rank CTA of the other pair (4-CTA cluster only)
    cid = bx // CLX
    ncl = gx // CLX

    smem = cutlass.utils.SmemAllocator()
    fA = smem.allocate_tensor(F32, fA_layout, byte_alignment=1024)  # unswizzled: row m at m + 128 k
    fB = smem.allocate_tensor(F32, fB_layout.outer, byte_alignment=1024, swizzle=fB_layout.inner)
    rB00 = smem.allocate_tensor(BF16, sB_layout.outer, byte_alignment=1024)  # bh, half 0
    rB01 = smem.allocate_tensor(BF16, sB_layout.outer, byte_alignment=1024)  # bh, half 1
    rB10 = smem.allocate_tensor(BF16, sB_layout.outer, byte_alignment=1024)  # bl, half 0
    rB11 = smem.allocate_tensor(BF16, sB_layout.outer, byte_alignment=1024)  # bl, half 1
    sE = smem.allocate_tensor(F32, eS_layout.outer, byte_alignment=1024, swizzle=eS_layout.inner)
    A_FULL = 0
    A_EMPTY = SA
    B_FULL = 2 * SA
    B_EMPTY = 3 * SA
    P_FULL = (
        4 * SA
    )  # leader only: A pieces + B pieces of MMA half 0 (A and B split warps of both CTAs)
    P_EMPTY = (
        P_FULL + S16
    )  # MMA commit after both halves (multicast to the pair): A and B half 1 pieces free
    P_FULL1 = P_EMPTY + S16  # leader only: B pieces of MMA half 1 (B split warps of both CTAs)
    P_EMPTY0 = P_FULL1 + S16  # MMA commit after half 0 (multicast): B half 0 pieces free
    ACC_FULL = P_EMPTY0 + S16
    ACC_EMPTY = ACC_FULL + TS_NSLOT
    NBAR = ACC_EMPTY + TS_NSLOT
    s_mb = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR), byte_alignment=16)
    s_tm = smem.allocate_tensor(I32, cute.make_layout(4), byte_alignment=16)
    mb = s_mb.iterator

    def sview(t, lay):
        return cute.make_tensor(cute.recast_ptr(t.iterator, lay.inner, dtype=BF16), lay.outer)

    if tid == 0:
        for i in cutlass.range_constexpr(SA):
            # odd-base fallback (generic smem stores instead of TMA): every lane of the producer / consumer warps
            # arrives after its own stores / loads, so each lane's accesses are released by its own arrive
            cute.arch.mbarrier_init(mb + A_FULL + i, 1 + 31 * amis)
            cute.arch.mbarrier_init(mb + A_EMPTY + i, SPLW * (1 + 31 * amis))
            cute.arch.mbarrier_init(mb + B_FULL + i, 1 + 31 * bmis)
            cute.arch.mbarrier_init(
                mb + B_EMPTY + i, 2 * SPLW * (1 + shared_b) * (1 + 31 * bmis)
            )  # A + B split
        for i in cutlass.range_constexpr(S16):
            cute.arch.mbarrier_init(mb + P_FULL + i, 4 * SPLW)  # A and B split warps of both CTAs
            cute.arch.mbarrier_init(mb + P_EMPTY + i, 1)
            cute.arch.mbarrier_init(mb + P_FULL1 + i, 4 * SPLW)  # A and B split warps of both CTAs
            cute.arch.mbarrier_init(mb + P_EMPTY0 + i, 1)
        for i in cutlass.range_constexpr(TS_NSLOT):
            cute.arch.mbarrier_init(mb + ACC_FULL + i, 1)
            cute.arch.mbarrier_init(mb + ACC_EMPTY + i, 2 * EPI_WARPS)
    cute.arch.mbarrier_init_fence()
    cute.arch.cluster_arrive()
    # the schedule arithmetic (integer divisions) overlaps the cluster barrier instead of delaying the barrier init
    if wi == TMA_WARP:
        cpasync.prefetch_descriptor(tma_a)
        cpasync.prefetch_descriptor(tma_b)
    M = mC.shape[0]
    N = mC.shape[1]
    mtp = I32((M + CLX * W_BM - 1) // (CLX * W_BM))
    ntn = I32((N + W_BN - 1) // W_BN)
    two = I32(0)
    NKL1 = I32(0)
    S1 = I32(0)
    nft = cutlass.max((TAILF - cid + ncl - 1) // ncl, 0)
    n_full = nft
    np_ = cutlass.max(S0 * RM - cid + ncl - 1, 0) // ncl
    ne = n_full + np_
    e_mp = I32(0)
    e_nb = I32(0)
    e_kb0 = I32(0)
    e_nk = I32(0)
    total_part = I32(0)
    if wi == TMA_WARP:
        if ne > 0:  # the producer's first work entry, ready when the cluster barrier completes
            e_mp, e_nb, e_kb0, e_nk, e4, e5, e6, e7 = _entry2(
                0, cid, ncl, n_full, two, NKL0, NKL1, S0, S1, RM, TAILF, mtp, ntn, NAR
            )
    if wi >= SPL_WARP0 and wi < SPL_WARP0 + 2 * SPLW:  # split warps: their stage count
        for q in cutlass.range(np_):
            _, _, _, nkq, _, _, _, _ = _entry2(
                n_full + q, cid, ncl, n_full, two, NKL0, NKL1, S0, S1, RM, TAILF, mtp, ntn, NAR
            )
            total_part += nkq
    cute.arch.cluster_wait()
    cute.arch.griddepcontrol_launch_dependents()

    if wi == TMA_WARP:
        # ------------------------------------------------------------ producer: this CTA's fp32 A rows and its fp32
        # B half (128 N) per 32-k stage; B in 2 multicast slices of 64 N: slice pr when the two pairs share it
        # (4-CTA cluster), both slices otherwise. Odd bases: predicated in-view global loads instead of TMA.
        cute.arch.setmaxregister_decrease(REG_DMA)
        jbase = I32(0)
        mp = e_mp
        nb = e_nb
        kb0 = e_kb0
        nk = e_nk
        for it in cutlass.range(ne):
            bm = CLX * mp + 2 * pr + rank
            bn = 2 * nb + rank
            gA0 = cute.local_tile(mTA, (W_BM, W_BKL), (bm, None))
            gB0 = cute.local_tile(mTB, (W_BM, W_BKL), (bn, None))
            for ii in cutlass.range(nk):
                i = kb0 + ii
                j = jbase + ii
                s = j % SA
                if j >= SA:
                    cute.arch.mbarrier_wait(mb + A_EMPTY + s, ((j // SA) - 1) % 2)
                if amis == 1:
                    _ldg_stage(mA, AS, bm * W_BM, i * W_BKL, fA[None, None, s], lane)
                    cute.arch.mbarrier_arrive(mb + A_FULL + s)  # every lane (count 32)
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mb + A_FULL + s, W_BM * W_BKL * 4)
                    tAs, tAg = cpasync.tma_partition(
                        tma_a,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(fA[None, None, s], 0, 2),
                        cute.group_modes(gA0[None, None, i], 0, 2),
                    )
                    cute.copy(
                        tma_a,
                        tAg,
                        tAs,
                        tma_bar_ptr=mb + A_FULL + s,
                        cache_policy=cutlass.Int64(L2_EVICT_LAST),
                    )
                if j >= SA:
                    cute.arch.mbarrier_wait(mb + B_EMPTY + s, ((j // SA) - 1) % 2)
                bar = mb + B_FULL + s
                if bmis == 1:
                    _ldg_stage(mB, BS, bn * W_BM, i * W_BKL, fB[None, None, s], lane)
                    cute.arch.mbarrier_arrive(bar)  # every lane (count 32)
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(bar, W_BM * W_BKL * 4)
                    if (shared_b == 0) or (pr == 0):
                        tBs0, tBg0 = cpasync.tma_partition(
                            tma_b,
                            0,
                            cute.make_layout(2),
                            cute.group_modes(fB[None, None, s], 0, 2),
                            cute.group_modes(gB0[None, None, i], 0, 2),
                        )
                        cute.copy(
                            tma_b,
                            tBg0,
                            tBs0,
                            tma_bar_ptr=bar,
                            mcast_mask=b_mcast_mask,
                            cache_policy=cutlass.Int64(L2_EVICT_LAST),
                        )
                    if (shared_b == 0) or (pr == 1):
                        tBs1, tBg1 = cpasync.tma_partition(
                            tma_b,
                            1,
                            cute.make_layout(2),
                            cute.group_modes(fB[None, None, s], 0, 2),
                            cute.group_modes(gB0[None, None, i], 0, 2),
                        )
                        cute.copy(
                            tma_b,
                            tBg1,
                            tBs1,
                            tma_bar_ptr=bar,
                            mcast_mask=b_mcast_mask,
                            cache_policy=cutlass.Int64(L2_EVICT_LAST),
                        )
            jbase += nk
            if it + 1 < ne:  # next entry's coordinates while the ring drains
                mp, nb, kb0, nk, f4, f5, f6, f7 = _entry2(
                    it + 1, cid, ncl, n_full, two, NKL0, NKL1, S0, S1, RM, TAILF, mtp, ntn, NAR
                )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
    else:
        # every warp but the TMA producer (which starts loading right after the cluster barrier): TMEM allocation
        if wi == 0:
            cute.arch.alloc_tmem(2 * W_BN, s_tm.iterator, is_two_cta=True)
        cute.arch.barrier(barrier_id=5, number_of_threads=NTHR_TS - 32)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, 16, s_tm.iterator)
        if wi == 0:
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)

        # 1-CTA (128 x 128) TMEM views: accumulator slots (epilogue loads) and the A piece ring (split-warp stores),
        # both in 16-column chunks
        acc1 = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((W_BM, TS_HALF)))
        epi_tiler = ((cute.size(acc1, mode=[0, 0]), W_EPI),)
        cC_epi = cute.zipped_divide(
            tiled_mma1.get_slice(0).partition_C(cute.make_identity_tensor((W_BM, TS_HALF))),
            epi_tiler,
        )
        if wi == MMA_WARP:
            cute.arch.setmaxregister_decrease(REG_DMA)
            if rank == 0:
                # -------------------------------------------------------- MMA issuer (leader CTA only): per 32-k stage
                # and MMA half h (h major: the slot of (g, 0) drains while (g, 1) and (g + 1, 0) run) the two k16
                # blocks x three terms, A from TMEM, B from smem
                acc_fake = tiled_mma.make_fragment_C(
                    tiled_mma.partition_shape_C((2 * W_BM, TS_HALF))
                )
                a_fake = tiled_mma.make_fragment_A(tiled_mma.partition_shape_A((2 * W_BM, 16)))
                uB = (
                    (
                        tiled_mma.make_fragment_B(sview(rB00, uB_layout)),
                        tiled_mma.make_fragment_B(sview(rB10, uB_layout)),
                    ),
                    (
                        tiled_mma.make_fragment_B(sview(rB01, uB_layout)),
                        tiled_mma.make_fragment_B(sview(rB11, uB_layout)),
                    ),
                )
                jbase = I32(0)
                gbase = I32(0)
                for it in cutlass.range(ne):
                    mp, nb, kb0, nk, is_part, h, sidx, ch = _entry2(
                        it, cid, ncl, n_full, two, NKL0, NKL1, S0, S1, RM, TAILF, mtp, ntn, NAR
                    )
                    for jj in cutlass.range(nk):
                        j = jbase + jj
                        s = j % S16
                        g = gbase + jj // PROMOTE
                        notfirst = (jj % PROMOTE) != 0
                        cute.arch.mbarrier_wait(
                            mb + P_FULL + s, (j // S16) % 2
                        )  # both CTAs' A and B half 0 pieces
                        for hh in cutlass.range_constexpr(2):
                            if cutlass.const_expr(hh == 1):
                                cute.arch.mbarrier_wait(
                                    mb + P_FULL1 + s, (j // S16) % 2
                                )  # B half 1 pieces
                            si = 2 * g + hh
                            slot = si % TS_NSLOT
                            if ((jj % PROMOTE) == 0) and (si >= TS_NSLOT):
                                cute.arch.mbarrier_wait(
                                    mb + ACC_EMPTY + slot, ((si - TS_NSLOT) // TS_NSLOT) % 2
                                )
                            tAccS = cute.make_tensor(tmem_ptr + slot * TS_HALF, acc_fake.layout)
                            for q in cutlass.range_constexpr(W_BKL // 16):
                                for pi in cutlass.range_constexpr(len(TERMS_TS)):
                                    ia, ib = TERMS_TS[pi]
                                    tA = cute.make_tensor(
                                        cute.recast_ptr(
                                            tmem_ptr + (TS_ABASE + s * W_BKL + q * 16 + ia * 8),
                                            dtype=BF16,
                                        ),
                                        a_fake.layout,
                                    )
                                    if cutlass.const_expr(pi == 0 and q == 0):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, notfirst)
                                    else:
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        tiled_mma,
                                        tAccS,
                                        tA[None, None, 0],
                                        uB[hh][ib][None, None, q, s],
                                        tAccS,
                                    )
                            if ((jj % PROMOTE) == PROMOTE - 1) or (jj == nk - 1):
                                with cute.arch.elect_one():
                                    tcgen05.commit(
                                        mb + ACC_FULL + slot, pmask, tcgen05.CtaGroup.TWO
                                    )
                            if cutlass.const_expr(hh == 0):
                                with cute.arch.elect_one():
                                    tcgen05.commit(mb + P_EMPTY0 + s, pmask, tcgen05.CtaGroup.TWO)
                        with cute.arch.elect_one():
                            tcgen05.commit(mb + P_EMPTY + s, pmask, tcgen05.CtaGroup.TWO)
                    jbase += nk
                    gbase += (nk + PROMOTE - 1) // PROMOTE
        elif wi >= ASPL0 and wi < ASPL0 + SPLW:
            # ------------------------------------------------------------ A split warps: this thread's A row (= its TMEM
            # lane: warp w % 4 owns lanes 32 (w % 4) ..) of each fp32 stage -> the TMEM A pieces of the stage
            cute.arch.setmaxregister_decrease(REG_SPL)
            stid = tid - 32 * ASPL0
            tA_tm = cute.make_tensor(tmem_ptr + TS_ABASE, acc1.layout)
            st_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16), F32)
            tst = tcgen05.make_tmem_copy(st_atom, cute.zipped_divide(tA_tm, epi_tiler)[None, 0])
            thr_st = tst.get_slice(stid)
            tSt = thr_st.partition_D(cute.zipped_divide(tA_tm, epi_tiler))
            tSt_c = thr_st.partition_S(cC_epi)
            v16 = cute.make_rmem_tensor(tSt_c[None, None, 0].shape, F32)
            xa = cute.make_rmem_tensor(cute.make_layout(W_BKL), F32)
            xb = v4f.get_slice(
                stid
            )  # the B split warps' partition: these warps take the last TS_KBA k iterations of half 1
            yb = v4h.get_slice(stid)
            tB01 = yb.partition_D(sview(rB01, sB_layout))
            tB11 = yb.partition_D(sview(rB11, sB_layout))
            total = nft * NKL0 + total_part
            for q in cutlass.range(
                (total + USPL - 1) // USPL
            ):  # ring indices unrolled: static smem / TMEM offsets
                for c in cutlass.range_constexpr(USPL):
                    if USPL * q + c < total:
                        sa = c % SA
                        s16 = c % S16
                        ph = (q * (USPL // SA) + c // SA) % 2
                        if (q >= 1) or (c >= S16):
                            cute.arch.mbarrier_wait(
                                mb + P_EMPTY + s16, (q * (USPL // S16) + c // S16 - 1) % 2
                            )
                        cute.arch.mbarrier_wait(mb + A_FULL + sa, ph)
                        fAs = fA[None, None, sa]
                        for k in cutlass.range_constexpr(W_BKL):
                            xa[k] = fAs[stid, k]
                        for qq in cutlass.range_constexpr(W_BKL // 16):
                            _a_pieces(xa, qq, v16)
                            cute.copy(tst, v16, tSt[None, None, (W_BKL // 16) * s16 + qq])
                        cute.arch.fence_view_async_tmem_store()
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(mb + P_FULL + s16, lead)  # to the pair leader
                        if (lane == 0) or (amis == 1):
                            cute.arch.mbarrier_arrive(mb + A_EMPTY + sa)
                        # B pieces of MMA half 1, k iterations [nkb - TS_KBA, nkb) (the slot is free: P_EMPTY above)
                        cute.arch.mbarrier_wait(mb + B_FULL + sa, ph)
                        srcB1 = xb.partition_S(
                            cute.local_tile(fB[None, None, sa], (TS_BH, W_BKL), (1, 0))
                        )
                        nkb = cute.size(srcB1.shape[2])
                        for kb in cutlass.range_constexpr(TS_KBA // 2):
                            _split_half(
                                srcB1,
                                tB01[None, None, None, s16],
                                tB11[None, None, None, s16],
                                nkb - TS_KBA + 2 * kb,
                                2,
                            )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(
                                mb + P_FULL1 + s16, lead
                            )  # to the pair leader
                            if shared_b == 1:
                                cute.arch.mbarrier_arrive(
                                    mb + B_EMPTY + sa, bpeer
                                )  # the peer multicast into us too
                        if (lane == 0) or (bmis == 1):
                            cute.arch.mbarrier_arrive(mb + B_EMPTY + sa)
        elif wi >= BSPL0 and wi < BSPL0 + SPLW:
            # ------------------------------------------------------------ B split warps: this CTA's fp32 B half -> the
            # bf16 smem pieces of the two MMA halves (smem B columns [64 h, 64 h + 64))
            cute.arch.setmaxregister_decrease(REG_BSP)
            stid = tid - 32 * BSPL0
            xb = v4f.get_slice(stid)
            yb = v4h.get_slice(stid)
            tB00 = yb.partition_D(sview(rB00, sB_layout))
            tB01 = yb.partition_D(sview(rB01, sB_layout))
            tB10 = yb.partition_D(sview(rB10, sB_layout))
            tB11 = yb.partition_D(sview(rB11, sB_layout))
            total = nft * NKL0 + total_part
            for q in cutlass.range((total + USPL - 1) // USPL):
                for c in cutlass.range_constexpr(USPL):
                    if USPL * q + c < total:
                        sa = c % SA
                        s16 = c % S16
                        ph = (q * (USPL // SA) + c // SA) % 2
                        ep = (q * (USPL // S16) + c // S16 - 1) % 2
                        if (q >= 1) or (
                            c >= S16
                        ):  # half 0 pieces of the stage two back consumed (first MMA half)
                            cute.arch.mbarrier_wait(mb + P_EMPTY0 + s16, ep)
                        cute.arch.mbarrier_wait(mb + B_FULL + sa, ph)
                        srcB0 = xb.partition_S(
                            cute.local_tile(fB[None, None, sa], (TS_BH, W_BKL), (0, 0))
                        )
                        srcB1 = xb.partition_S(
                            cute.local_tile(fB[None, None, sa], (TS_BH, W_BKL), (1, 0))
                        )
                        nkb = cute.size(srcB0.shape[2])
                        for kb in cutlass.range_constexpr(nkb // (2 * SNB)):
                            _split_half(
                                srcB0,
                                tB00[None, None, None, s16],
                                tB10[None, None, None, s16],
                                kb * 2 * SNB,
                                2 * SNB,
                            )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(
                                mb + P_FULL + s16, lead
                            )  # half 0 pieces, to the pair leader
                        if (q >= 1) or (
                            c >= S16
                        ):  # the whole stage two back consumed (second MMA half)
                            cute.arch.mbarrier_wait(mb + P_EMPTY + s16, ep)
                        for kb in cutlass.range_constexpr((nkb - TS_KBA) // (2 * SNB)):
                            _split_half(
                                srcB1,
                                tB01[None, None, None, s16],
                                tB11[None, None, None, s16],
                                kb * 2 * SNB,
                                2 * SNB,
                            )
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(
                                mb + P_FULL1 + s16, lead
                            )  # half 1 pieces, to the pair leader
                            if shared_b == 1:
                                cute.arch.mbarrier_arrive(
                                    mb + B_EMPTY + sa, bpeer
                                )  # the peer multicast into us too
                        if (lane == 0) or (bmis == 1):
                            cute.arch.mbarrier_arrive(mb + B_EMPTY + sa)
        elif wi < EPI_WARPS:
            # ------------------------------------------------------------ promotion / epilogue warps
            cute.arch.setmaxregister_increase(REG_EPI)
            ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), F32)
            epi8 = ((cute.size(acc1, mode=[0, 0]), 8),)
            tAcc0 = cute.make_tensor(tmem_ptr, acc1.layout)
            tld = tcgen05.make_tmem_copy(ld_atom, cute.zipped_divide(tAcc0, epi8)[None, 0])
            thr_ld = tld.get_slice(tid % 128)
            tLd_c = thr_ld.partition_D(
                cute.zipped_divide(
                    tiled_mma1.get_slice(0).partition_C(cute.make_identity_tensor((W_BM, TS_HALF))),
                    epi8,
                )
            )
            NCH = W_BN // W_EPI // 2
            half = wi // 4
            vt = cute.make_rmem_tensor(tLd_c[None, None, 0].shape, F32)
            racc = cute.make_rmem_tensor((W_EPI, NCH), F32)
            yold = cute.make_rmem_tensor((W_EPI, 2), F32)
            gbase = I32(0)
            mp = I32(0)
            nb = I32(0)
            nk = I32(0)
            is_part = I32(0)
            h = I32(0)
            sidx = I32(0)
            if ne > 0:
                mp, nb, x2, nk, is_part, h, sidx, x7 = _entry2(
                    0, cid, ncl, n_full, two, NKL0, NKL1, S0, S1, RM, TAILF, mtp, ntn, NAR
                )
            n_mp = mp
            n_nb = nb
            n_nk = nk
            n_ip = is_part
            n_h = h
            n_sidx = sidx
            for it in cutlass.range(ne):
                bm = CLX * mp + 2 * pr + rank
                ngrp_e = (nk + PROMOTE - 1) // PROMOTE
                racc.fill(0.0)  # 0 + p = p exactly: the first partial of the tile is taken as is
                for gg in cutlass.range(ngrp_e):
                    g = gbase + gg
                    for hh in cutlass.range_constexpr(2):
                        si = 2 * g + hh
                        slot = si % TS_NSLOT
                        cute.arch.mbarrier_wait(mb + ACC_FULL + slot, (si // TS_NSLOT) % 2)
                        tLd_s = thr_ld.partition_S(
                            cute.zipped_divide(
                                cute.make_tensor(tmem_ptr + slot * TS_HALF, acc1.layout), epi8
                            )
                        )
                        _ts_promote(tld, tLd_s, half, hh, vt, racc, ZR)
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(mb + ACC_EMPTY + slot, lead)
                    if gg == 0:
                        if (
                            it + 1 < ne
                        ):  # the next entry's coordinates inside the mainloop, not at the tile switch
                            n_mp, n_nb, y2, n_nk, n_ip, n_h, n_sidx, y7 = _entry2(
                                it + 1,
                                cid,
                                ncl,
                                n_full,
                                two,
                                NKL0,
                                NKL1,
                                S0,
                                S1,
                                RM,
                                TAILF,
                                mtp,
                                ntn,
                                NAR,
                            )
                if is_part == 1:
                    wrow = (
                        (h * RM + sidx) * (CLX * W_BM)
                        + (2 * pr + rank) * W_BM
                        + (wi % 4) * W_EPI_ROWS
                    )
                    _w_store_ws_coalesced(
                        mWS0.iterator.toint(), sE, racc, wi % 4, lane, half, wrow, NCH
                    )
                else:
                    _w_store_tma(
                        tma_c,
                        mTC,
                        sE,
                        racc,
                        wi % 4,
                        lane,
                        half,
                        bm * (W_BM // W_EPI_ROWS) + wi % 4,
                        nb * (W_BN // W_BOX),
                        NCH,
                        mC,
                        0,
                        yold,
                    )
                gbase += ngrp_e
                mp = n_mp
                nb = n_nb
                nk = n_nk
                is_part = n_ip
                h = n_h
                sidx = n_sidx
            if lane == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        else:
            cute.arch.setmaxregister_decrease(
                REG_DMA
            )  # idle warps 18, 19 (same setmaxnreg as their warpgroup)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if wi == 0:
            cute.arch.dealloc_tmem(tmem_ptr, 2 * W_BN, is_two_cta=True)


@cute.jit
def ts_persist_host(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
    mWS0: cute.Tensor,
    ncl: cutlass.Int32,
    NKL0: cutlass.Int32,
    S0: cutlass.Int32,
    RM: cutlass.Int32,
    TAILF: cutlass.Int32,
    AS: cutlass.Int32,
    BS: cutlass.Int32,
    ZR: cutlass.Int32,
    stream: cuda.CUstream,
    PROMOTE: cutlass.Constexpr,
    NAR: cutlass.Constexpr,
    SA: cutlass.Constexpr,
    S16: cutlass.Constexpr,
    USPL: cutlass.Constexpr,
    SPLW: cutlass.Constexpr,
    REG_EPI: cutlass.Constexpr,
    REG_SPL: cutlass.Constexpr,
    REG_BSP: cutlass.Constexpr,
    REG_DMA: cutlass.Constexpr,
    SNB: cutlass.Constexpr,
    CLX: cutlass.Constexpr,
):
    mn = OperandMajorMode.MN
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BF16,
        BF16,
        OperandMajorMode.K,
        mn,
        F32,
        tcgen05.CtaGroup.TWO,
        (2 * W_BM, TS_HALF),
        tcgen05.OperandSource.TMEM,
    )
    tiled_mma1 = sm100_utils.make_trivial_tiled_mma(
        BF16, BF16, mn, mn, F32, tcgen05.CtaGroup.ONE, (W_BM, TS_HALF)
    )
    sB_layout = sm100_utils.make_smem_layout(mn, (TS_BH, W_BKL), BF16, S16)
    uB_layout = sm100_utils.make_smem_layout_b(tiled_mma, (2 * W_BM, TS_HALF, W_BKL), BF16, S16)
    fA_layout = cute.make_layout((W_BM, W_BKL, SA), stride=(1, W_BM, W_BM * W_BKL))
    fA_one = cute.make_layout((W_BM, W_BKL), stride=(1, W_BM))
    fB_layout = _w_f32_mn_layout(True, SA)
    fB_one = _w_f32_mn_layout(False)
    tma_a, mTA = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mA, fA_one, (W_BM, W_BKL)
    )
    tma_b, mTB = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SMulticastOp(), mB, fB_one, (W_BM, W_BKL), num_multicast=2
    )
    tma_c, mTC = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileS2GOp(), mC, _w_epi_layout(0), (W_EPI_ROWS, W_BOX)
    )
    kern = ts_persist_kernel(
        mA,
        mB,
        mC,
        tiled_mma,
        tiled_mma1,
        tma_a,
        mTA,
        tma_b,
        mTB,
        _w_v4(F32, TS_BH, 32 * SPLW),
        _w_v4(BF16, TS_BH, 32 * SPLW),
        fA_layout,
        fB_layout,
        sB_layout,
        uB_layout,
        tma_c,
        mTC,
        _w_epi_layout(4 * EPI_NB),
        mWS0,
        NKL0,
        S0,
        RM,
        TAILF,
        AS,
        BS,
        ZR,
        PROMOTE,
        NAR,
        SA,
        S16,
        USPL,
        SPLW,
        REG_EPI,
        REG_SPL,
        REG_BSP,
        REG_DMA,
        SNB,
        CLX,
    )
    if cutlass.const_expr(CLX == 4):
        kern.launch(
            grid=(CLX * ncl, 1, 1),
            block=(NTHR_TS, 1, 1),
            cluster=(CLX, 1, 1),
            fallback_cluster=(2, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )
    else:
        kern.launch(
            grid=(CLX * ncl, 1, 1),
            block=(NTHR_TS, 1, 1),
            cluster=(CLX, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )


@cute.jit
def x3s_tail_reduce_host(
    mWS0: cute.Tensor,
    mC: cute.Tensor,
    mtp: cutlass.Int32,
    ntn: cutlass.Int32,
    TAILT: cutlass.Int32,
    RM: cutlass.Int32,
    nblk: cutlass.Int32,
    stream: cuda.CUstream,
    CLX: cutlass.Constexpr,
    SP: cutlass.Constexpr,
):
    x3s_tail_reduce_kernel(mWS0, mC, mtp, ntn, TAILT, RM, CLX, SP).launch(
        grid=(nblk, 1, 1), block=(W_BN, 1, 1), stream=stream, use_pdl=True
    )


# ================================================================================================ host wrapper
PROMOTE_BLOCKS = 4  # 32-k MMA blocks per promoted partial (128 k, the contract bound)
K_ALIGN, K_MIN = 64, 256
_CACHE: dict = {}
_SMS: dict = {}
# (SA fp32 stages, S16 piece stages, split unroll, PROMOTE, SPLW, REG_EPI, REG_SPL, REG_DMA, B split batch)
# setmaxnreg is uniform per warpgroup: 2 x 4 REG_EPI + 4 REG_SPL + 4 REG_DMA <= 512 registers per lane quad.
TS_CFG = (2, TS_S16, 2, 2, 4, 176, 64, 40, 24, 1)
NTHR_TS = 640  # 20 warps: 0-7 promotion / epilogue, 8-11 A split, 12 to 15 B split, 16 TMA, 17 MMA, 18 and 19 idle


def compile_ts(cl, short_m):
    SA, S16, USPL, PROMOTE, SPLW, REG_EPI, REG_SPL, REG_BSP, REG_DMA, SNB = TS_CFG
    if short_m:
        PROMOTE = 1  # the numerically sensitive M <= 128 path promotes every 64 k
    ma = cute.sym_int64(divisibility=1, symbol="MA")
    nb = cute.sym_int64(divisibility=1, symbol="NB")
    m = cute.sym_int64(divisibility=1, symbol="M")
    n = cute.sym_int64(divisibility=128, symbol="N")
    lda = cute.sym_int64(divisibility=4)
    ldb = cute.sym_int64(divisibility=4)
    k = cute.sym_int64(divisibility=1, symbol="K0")  # the TRUE reduction extent (>= 1)
    fa = make_fake_tensor(F32, (ma, k), stride=(1, lda), assumed_align=16)  # a^T: M contiguous
    fb = make_fake_tensor(F32, (nb, k), stride=(1, ldb), assumed_align=16)  # b^T: N contiguous
    fc = make_fake_tensor(
        F32, (m, n), stride=(cute.sym_int64(divisibility=W_EPI), 1), assumed_align=16
    )
    fw = make_fake_tensor(
        F32,
        (
            cute.sym_int64(divisibility=1, symbol="MW0"),
            cute.sym_int64(divisibility=1, symbol="NW0"),
        ),
        stride=(cute.sym_int64(divisibility=W_EPI), 1),
        assumed_align=16,
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ts_persist_host,
        fa,
        fb,
        fc,
        fw,
        cutlass.Int32(1),
        cutlass.Int32(8),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        stream,
        PROMOTE,
        8,
        SA,
        S16,
        USPL,
        SPLW,
        REG_EPI,
        REG_SPL,
        REG_BSP,
        REG_DMA,
        SNB,
        cl,
        options="--enable-tvm-ffi",
    )


def compile_reduce_x3s(cl, sp):
    def fws(sym):
        return make_fake_tensor(
            F32,
            (
                cute.sym_int64(divisibility=1, symbol="M" + sym),
                cute.sym_int64(divisibility=1, symbol="N" + sym),
            ),
            stride=(cute.sym_int64(divisibility=W_EPI), 1),
            assumed_align=16,
        )

    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        x3s_tail_reduce_host,
        fws("W0"),
        fws("C"),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(1),
        stream,
        cl,
        sp,
        options="--enable-tvm-ffi",
    )


def tail_plan(M: int, K: int, N: int, sms: int, cl: int = CL, maxp: int = MAXP_X3):
    """The host schedule of the last (partial) round (sp = 0: every cluster walks its tiles; sp >= 2: the
    last round's `rem` tiles are each computed as sp K-parts into an fp32 workspace, summed in fixed order by a
    second launch)."""
    mtp = (M + cl * W_BM - 1) // (cl * W_BM)
    ntn = (N + W_BN - 1) // W_BN
    tiles = mtp * ntn
    ncl = max(1, sms // cl)
    nkl = K // 32  # the cost model counts 32-k blocks
    full, rem = divmod(tiles, ncl)
    best_s, best_cost = 0, 0.94 * nkl
    if rem > 0:
        for sp in range(2, maxp + 1):
            if nkl // sp < 2 * PROMOTE_BLOCKS:
                break
            rounds = -(-(sp * rem) // ncl)
            cost = rounds * (-(-nkl // sp)) + 10.5 + 0.35 * sp * rem
            if cost < best_cost - 2.0:
                best_s, best_cost = sp, cost
    return best_s, full, rem, mtp, ntn, ncl


def padded_k(r: int) -> int:
    return max(K_MIN, -(-r // K_ALIGN) * K_ALIGN)


def _sms(dev: torch.device) -> int:
    sms = _SMS.get(dev.index)
    if sms is None:
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _SMS[dev.index] = sms
    return sms


def _fn(key, dev, compiler, *args):
    fn = _CACHE.get((key, dev))
    if fn is None:
        fn = compiler(*args)
        _CACHE[(key, dev)] = fn
    return fn


def gemm_x3s_flat(
    a: torch.Tensor,
    b: torch.Tensor,
    R: int,
    M: int,
    N: int,
    a_ld: int,
    a_off: int,
    b_ld: int,
    b_off: int,
    y: torch.Tensor,
) -> None:
    """y (M, N) = the x3s sum of A^T B from the flat fp32 buffers (A = a[a_off + i a_ld + j], B = b[b_off + i b_ld +
    j]). One reduction chunk over Kp = max(256, ceil64(R)) (true rows in the TMA descriptors, zero-filled tail),
    tail_plan K-parts + one PDL reduce launch."""
    dev = a.device.index
    sms = _sms(a.device)
    kp = padded_k(R)
    cl = 2 if 0 < M % (CL * W_BM) <= 2 * W_BM else CL
    maxp = MAXP_X3 if M > W_BM else MAXP_SHORT_M
    sp0, full, rem, mtp, ntn, ncl_p = tail_plan(M, kp, N, sms, cl, maxp)
    tiles = mtp * ntn
    if sp0 > 0:
        s0, tailf, ncl = sp0, tiles - rem, ncl_p
    else:
        s0, tailf = 0, tiles
        rounds = (tiles + ncl_p - 1) // ncl_p
        ncl = min(tiles, (tiles + rounds - 1) // rounds)
    sa_ = (
        a_off % 4
    )  # TMA maps start at the 16-byte aligned element below the view; columns shift by the remainder
    sb_ = b_off % 4
    va = a.as_strided((M + sa_, R), (1, a_ld), a.storage_offset() + a_off - sa_)
    vb = b.as_strided((N + sb_, R), (1, b_ld), b.storage_offset() + b_off - sb_)
    nkl0 = kp // W_BKL
    ws0 = (
        torch.empty((s0 * rem * cl * W_BM, W_BN), dtype=torch.float32, device=y.device) if s0 else y
    )
    short_m = M <= W_BM
    fn = _fn(("ts", cl, short_m), dev, compile_ts, cl, short_m)
    fn(va, vb, y, ws0, ncl, nkl0, s0, rem, tailf, sa_, sb_, 0)  # ZR = 0 (see _ts_promote)
    if s0:
        fr = _fn(("reduce_x3s", cl, s0), dev, compile_reduce_x3s, cl, s0)
        fr(ws0, y, mtp, ntn, tailf, rem, (cl * W_BM // RED_ROWS) * rem)
