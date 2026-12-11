# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kernel Factory source SHA256: 41f0f7a12e548416581033be9728400ea2a566eb390c7855ba55714639b2895b

"""Final fused UMA-S radial-FC3 and Wigner backward schedule for SM90a."""

# Fused UMA-S radial-FC3 forward recompute + Wigner backward + radial-FC3 dX
# CuTe DSL, Hopper sm_90a. Warp-specialized, one CTA per 64-edge tile, 512 threads:
#   warpgroup 0    : TMA producer (weight K32 blocks, two scaled FP16 pieces / 24KB stage, optional cluster multicast)
#   warpgroup 1    : MMA warpgroup. forward radial WGMMA (SS mode, two scaled FP16 source pieces staged
#                    in SMEM) -> radial (+bias) staged in SMEM; radial-dX WGMMA (RS mode,
#                    grad_radial split in registers) accumulating groups 0..11 in order.
#   warpgroup 2, 3 : Wigner adjoint warpgroups, warp-per-row mapping: warp w owns tile rows 8w..8w+7, lane l
#                    owns channels 4l..4l+3. Rows are processed sequentially with the configured gm stream
#                    and the x gathers prefetched one row ahead in
#                    registers (reused across equal consecutive nodes), grad_x contributions accumulated over
#                    runs of equal node ids and deposited with one relaxed red.v4 per run, grad_wigner reduced
#                    with a lane-halving shuffle tree. The fused bias is added by the Wigner warps from hoisted
#                    per-group registers and grad_radial readiness is signalled before the last row's grad_wigner reduction.
# No [E,1536] radial / grad_radial tensor is ever materialised: per group one 64x128 fp32 tile lives in a
# bounded SMEM ring of NR buffers (radial in, grad_radial overwritten in place).
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import OperandMajorMode, warpgroup
from cutlass.experimental import primitives as prims
from cutlass.memory import SmemAllocator
from cutlass.tensor_utils import LayoutEnum

from nvalchemi_models.models.uma._kernels.common.radial_wigner_math import (
    PAIRS,
    local_adjoint,
    ordered_dot,
)
from nvalchemi_models.models.uma._kernels.common.row_scaling import (
    row_scale_from_amax,
    row_unscale_factor,
)

from ._cache_policy import make_l2_policy
from .partial_sums import (
    PRODUCT_UNSCALE,
    add_partial,
    add_scaled_partial,
    rescale_rows,
    split_scaled_fp16,
)

CH = 128
GROUPS = 12
FULL_ROWS = 9
WW = 35
TILE_M = 64  # edges per CTA
NUM_THREADS = 512  # producer WG + MMA WG + 2 Wigner WGs
KB = 64  # K64 TMA stage; arithmetic remains fresh K32 partials
KPS = KB // 16  # K16 blocks per stage
STAGES = 2  # two K64 stages, two FP16 planes each
NR = 3  # radial staging buffers
LAG = NR - 1  # dX(g) is issued LAG groups after fwd(g): MMA order fwd(g), dX(g - LAG)
R_PITCH = CH + 8  # padded fp32 row pitch (136)
CLUSTER_M = 2  # CTAs share the complete weight stream through split-box TMA multicast
PRODUCER_REGS = 24
MMA_REGS = 216
WIG_REGS = 136
NWIG = 256  # Wigner threads
RED_EVICT_LAST = True  # grad_x red.v4 atomics carry an L2::evict_last policy (keep the dirty grad_x lines resident)
XMAX = 5  # largest tiny-Wigner dimension
GM_L2_PF_WARP = False  # producer warp 1: prefetch.global.L2 of the next tile's group-0 gm rows, once per tile transition
# Retain the source-plane allocation size; the SS descriptor uses K_INTER below.
A_PITCH = CH  # K_INTER source planes need exactly TILE_M x CH halves
GM_CG = (
    True  # gm stream via ld.global.cg (L1 bypass) + L2::evict_first policy instead of ld.global.cs
)

# ---- source-node-range passes
NODE_BYTES = 2 * FULL_ROWS * CH * 4  # x_full + grad_x bytes per node (9216)
PASS_BYTES = 10 * 1024 * 1024  # target node working set per pass
MAX_PASSES = 16
PART_CHUNK = 4096  # edges per partition block
PART_THREADS = 512
PART_ROUNDS = PART_CHUNK // PART_THREADS

# pair spec: d = tiny wigner dim, x0 = first x row, ws = wigner offset,
# terms = [(gm_id, pair_block, k)]  :  grad_radial += g * y[k],  gy[k] = g * r
# Derive the Hopper staging view from the architecture-shared Wigner mapping.
PAIR_SPECS = {
    pair: dict(
        d=rows,
        x0=first,
        ws={1: 0, 3: 1, 5: 10}[rows],
        terms=[
            (tensor, output_row, (wigner_start - {1: 0, 3: 1, 5: 10}[rows]) // rows)
            for tensor, output_row, wigner_start in outputs
        ],
    )
    for pair, (first, rows, outputs) in enumerate(PAIRS)
}

# padded per-row coefficient slots in SMEM: (pair, term) -> float offset; width 4 (d<=3) or 8 (d=5)
WIG_SLOTS = {}
_off = 0
for _p in range(6):
    _spec = PAIR_SPECS[_p]
    WIG_SLOTS[_p] = []
    for _t in range(len(_spec["terms"])):
        WIG_SLOTS[_p].append(_off)
        _off += 8 if _spec["d"] == 5 else 4
WIG_ROW = _off  # 56 floats per row


# ------------------------------------------------------------------ trace-time helpers
def _red_plan(nv):
    """Lane-halving warp reduction plan for nv values: list of (xor offset, count, half)."""
    stages = []
    n = nv
    for o in (16, 8, 4, 2, 1):
        h = (n + 1) // 2
        stages.append((o, n, h))
        n = h
    return stages


def _log2(v):
    return {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}[v]


def _red_owner(nv):
    """Lane that ends up holding the total of value idx (idx -> lane)."""
    owners = {}
    for lane in range(32):
        lo, nreal = 0, nv
        for o, n, h in _red_plan(nv):
            if n > 1:
                if lane & o:
                    lo += h
                    nreal = max(0, nreal - h)
                else:
                    nreal = min(nreal, h)
        if nreal > 0 and lo not in owners:
            owners[lo] = lane
    assert sorted(owners.keys()) == list(range(nv))  # noqa: S101 - Static reduction ownership must cover every value.
    return owners


# ------------------------------------------------------------------ device helpers (no closure captures)
def _split_kblock(src_t, rowl0, rowl1, q, kb, par, fA0, fA1, f32, row_scales):
    """Normalize physical dR with this group's row scales, then split into halves."""
    for i in range(2):
        rowl = rowl0 if i == 0 else rowl1
        for jj in range(2):
            f2 = cute.make_rmem_tensor((2,), f32)
            cute.autovec_copy(src_t[(rowl, (None, q, 2 * kb + jj))], f2)
            if cutlass.const_expr(row_scales is not None):
                # Apply the group scale with round-to-nearest and no flush-to-zero.
                # Use the existing two-value temporary; S is derived once per group.
                for value in range(2):
                    f2[value] = cute.math.mul(
                        f2[value],
                        row_scales[i],
                        rounding=cute.math.RoundingMode.NEAREST_EVEN,
                        ftz=False,
                    )
            v32 = f2.load()
            if cutlass.const_expr(row_scales is not None):
                q0 = v32.to(cutlass.Float16)
                q1 = (v32 - q0.to(f32)).to(cutlass.Float16)
            else:
                q0, q1 = split_scaled_fp16(v32)
            fA0[((None, i, jj), 0, par)].store(q0)
            fA1[((None, i, jj), 0, par)].store(q1)


@cute.jit
def _wigner_radial_row(sR_row, sR_flat, buf, rl, lane, pair: cutlass.Constexpr):
    """Same four values; avoid a long-lived per-group vector base for p2/p5.

    TILE_M is 64 and each warp's rl is in [0, 63], including padded rows.
    The disjoint ring-slot bits make this OR exactly buf * TILE_M + rl.
    """
    if cutlass.const_expr(pair == 2 or pair == 5):
        return sR_flat[((buf << 6) | rl, (None, lane))]
    else:
        return sR_row[(buf, rl, (None, lane))]


@cute.jit
def _load_grad_row_scale_pair(maxima, buf, warp_in_wg, lane, kk):
    """One selector per lane, then full-warp broadcasts of the unchanged rows.

    Every consumer lane participates after the existing gradient-ready wait.
    Both half-warps select the same sixteen rows; kk and kk+8 are in [0,15].
    """
    owned_row = 16 * warp_in_wg + (lane & 15)
    owned_scale = row_scale_from_amax(maxima[(buf, owned_row)])
    scale0 = cute.arch.shuffle_sync(owned_scale, kk)
    scale1 = cute.arch.shuffle_sync(owned_scale, kk + 8)
    return scale0, scale1


@cute.jit
def _publish_grad_amax_pair(grf, pair, maxima_pairs, buf, row_pair, lane, hh: cutlass.Constexpr):
    """Retain hh=0's exact maximum and publish both adjacent rows at hh=1.

    All lanes still perform the original full-warp maximum for every row,
    including padded rows. Only lane zero copies the two FP32 bit patterns.
    The pair view aliases the original ring; its contiguous pair is 8-byte
    aligned. Both words precede the unchanged final-row ready arrival.
    """
    largest = cutlass.Int32(0)
    for index in cutlass.range_constexpr(4):
        bits = grf[index].bitcast(cutlass.Int32) & 0x7FFFFFFF
        largest = cutlass.max(largest, bits)
    largest = cute.arch.warp_redux_sync(largest, kind="max")
    pair[hh] = largest.bitcast(cutlass.Float32)
    if cutlass.const_expr(hh == 1):
        if lane == 0:
            cute.autovec_copy(pair, maxima_pairs[(buf, (None, row_pair))])


def _three_products(tiled_mma, tiled_mma_z, acc, par, st, kk, fA0, fA1, tRrB0, tRrB1, zero_init):
    """Issue the two cross terms, then the leading product."""
    if zero_init:
        cute.gemm(tiled_mma_z, acc, fA1[(None, None, par)], tRrB0[(None, None, kk, st)], acc)
    else:
        cute.gemm(tiled_mma, acc, fA1[(None, None, par)], tRrB0[(None, None, kk, st)], acc)
    cute.gemm(tiled_mma, acc, fA0[(None, None, par)], tRrB1[(None, None, kk, st)], acc)
    cute.gemm(tiled_mma, acc, fA0[(None, None, par)], tRrB0[(None, None, kk, st)], acc)


def _three_products_ss(mma, mma_z, acc, kb, st, kk, tA0, tA1, tB0, tB1, zero_init):
    """Issue the same products from the shared-memory source descriptors."""
    a0 = tA0[(None, None, kb)]
    a1 = tA1[(None, None, kb)]
    if zero_init:
        cute.gemm(mma_z, acc, a1, tB0[(None, None, kk, st)], acc)
    else:
        cute.gemm(mma, acc, a1, tB0[(None, None, kk, st)], acc)
    cute.gemm(mma, acc, a0, tB1[(None, None, kk, st)], acc)
    cute.gemm(mma, acc, a0, tB0[(None, None, kk, st)], acc)


# Global row coordinates widen before CuTe applies strides; tile-local IDs stay Int32.
def _prefetch_gm_group(pg0, pg1, pg2, els, g):
    """prefetch.global.L2 of the gm term blocks (4 x 128B lines per row and term) of group g for the rows in els
    (pure cache hint: no destination register, no scoreboard entry, not routed through the TMA queue)."""
    spec = PAIR_SPECS[g // 2]
    side = g % 2
    terms = spec["terms"]
    gv = _gm_view(pg0, pg1, pg2, terms[0][0])
    for tt in range(len(terms)):
        for el in els:
            for c in range(4):
                ptr = gv[(cutlass.Int64(el), terms[tt][1], side, (None, 0, c))].iterator
                prims.prefetch_l2(ptr)


def _store_radial(sR_acc, sBias_acc, acc_r, buf, g, rowl0, rowl1, q):
    """radial accumulator (bias-free) of the finished forward GEMM -> staging buffer (thread-private accumulator
    mapping). The fused bias is added by the Wigner warps from hoisted per-group bias registers (the same fp32 add),
    so the radial tile is published to the Wigner warps without the bias LDS/FADD pass on the MMA critical path."""
    for j in range(16):
        for i in range(2):
            rowl = rowl0 if i == 0 else rowl1
            sR_acc[(buf, rowl, (None, q, j))].store(acc_r[((None, i, j), 0, 0)].load())


def _gm_view(gm0_r, gm1_r, gm2_r, gm_id):
    return gm0_r if gm_id == 0 else (gm1_r if gm_id == 1 else gm2_r)


def _gm_load(gv, terms, el, side, lane, gfr, pol_gm=None):
    """Streaming load of the gm term blocks of row el (this lane's 4 channels). gm is a single-use 4.3 GB
    stream: ld.global.cg bypasses L1 allocation (no L1 line churn against the reused x rows) and the
    L2::evict_first policy keeps it from displacing the L2-resident x_full / grad_x working set."""
    for tt in range(len(terms)):
        if GM_CG:
            v4 = prims.load_ext(
                gv[(cutlass.Int64(el), terms[tt][1], side, (None, lane))].iterator,
                count=4,
                cache_modifier=prims.LoadCacheModifier.CG,
                l2_cache_hint=pol_gm,
            )
        else:
            v4 = prims.load_ext(
                gv[(cutlass.Int64(el), terms[tt][1], side, (None, lane))].iterator,
                count=4,
                cache_modifier=prims.LoadCacheModifier.CS,
            )
        for b in range(4):
            gfr[tt][b] = v4[b]


def _x_load(x_r, node, x0, d, lane, xfr):
    for jx in range(d):
        v4 = prims.load_ext(x_r[(cutlass.Int64(node), x0 + jx, (None, lane))].iterator, count=4)
        for b in range(4):
            xfr[jx][b] = v4[b]


def _x_copy(xsrc, xdst, d):
    for jx in range(d):
        for b in range(4):
            xdst[jx][b] = xsrc[jx][b]


@cute.jit
def _wig_row_dynamic(
    rf: cute.Tensor,
    gfr,
    xfr,
    wsel: cute.Tensor,
    gwp: cute.Tensor,
    grf: cute.Tensor,
    dxacc,
    terms: cutlass.Constexpr,
    order: cutlass.Constexpr,
    d: cutlass.Constexpr,
    accumulate: cutlass.Boolean,
):
    """Left-to-right tiny Wigner arithmetic for this lane's 4 channels of one edge row (radial includes bias).
    The full row math is shared by new and continued runs. Only the final
    dxacc update branches dynamically, so uninitialized dxacc is never read."""
    nterms = len(terms)
    for b in cutlass.range_constexpr(4):
        r = rf[b]
        ys = []
        for tt in cutlass.range_constexpr(nterms):
            coefficients = tuple(wsel[(tt, (jx % 4, jx // 4))] for jx in range(d))
            values = tuple(xfr[jx][b] for jx in range(d))
            ys.append(ordered_dot(coefficients, values, d))
        radial_terms, gys = [], []
        for tt in cutlass.range_constexpr(nterms):
            grad_radial, grad_rotated = local_adjoint(gfr[tt][b], r, ys[tt])
            radial_terms.append(grad_radial)
            gys.append(grad_rotated)
        gr = radial_terms[0]
        for tt in cutlass.range_constexpr(1, nterms):
            gr = gr + radial_terms[tt]
        grf[b] = gr
        for jx in cutlass.range_constexpr(d):
            coefficients = tuple(wsel[(order[oi], (jx % 4, jx // 4))] for oi in range(nterms))
            values = tuple(gys[order[oi]] for oi in range(nterms))
            v = ordered_dot(coefficients, values, nterms)
            if accumulate:
                dxacc[jx][b] = dxacc[jx][b] + v
            else:
                dxacc[jx][b] = v
        for tt in cutlass.range_constexpr(nterms):
            for jx in cutlass.range_constexpr(d):
                if cutlass.const_expr(b == 0):
                    gwp[(tt, jx)] = gys[tt] * xfr[jx][b]
                else:
                    gwp[(tt, jx)] = gwp[(tt, jx)] + gys[tt] * xfr[jx][b]


def _pad_get(vals, i, f32):
    """vals[i] or an exact zero pad beyond the end (trace-time helper)."""
    if i < len(vals):
        return vals[i]
    return f32(0.0)


def _deposit(gx_r, node, x0, d, lane, dxacc, pol_red=None):
    for jx in range(d):
        ptr = gx_r[(cutlass.Int64(node), x0 + jx, (None, lane))].iterator
        if RED_EVICT_LAST:
            prims.red(
                "add",
                "f32",
                ptr,
                dxacc[jx].load(),
                mem_order="relaxed",
                mem_scope="gpu",
                cache_hint=pol_red,
            )
        else:
            cute.arch.atomic_add(ptr, dxacc[jx].load(), scope="gpu")


# ====================================================================== edge partition (passes)
class EdgePartition:
    """Stable partition of the edge list into P source-node-range buckets (4 B / edge index)."""

    def __init__(self, P: int):
        self.P = P

    @cute.kernel
    def count_kernel(
        self, ei: cute.Tensor, counts: cute.Tensor, E: cutlass.Int32, N: cutlass.Int32
    ):
        P = self.P
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        smem = SmemAllocator()
        s_wc = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((16, P), stride=(P, 1)), byte_alignment=16
        )
        wc = []
        for bb in cutlass.range_constexpr(P):
            wc.append(cutlass.Int32(0))  # noqa: PERF401 - Preserve qualified constexpr unrolling and scalar construction.
        N64 = cutlass.Int64(N)
        for j in cutlass.range_constexpr(PART_ROUNDS):
            r = bidx * PART_CHUNK + j * PART_THREADS + tidx
            b = cutlass.Int32(P)
            if r < E:
                src = ei[(0, cutlass.Int64(r))]
                b = cutlass.Int32((cutlass.Int64(src) * P) // N64)
            for bb in cutlass.range_constexpr(P):
                m = cute.arch.vote_ballot_sync(b == bb)
                wc[bb] = wc[bb] + cute.arch.popc(m)
        if lane == 0:
            for bb in cutlass.range_constexpr(P):
                s_wc[(warp, bb)] = wc[bb]
        cute.arch.barrier()
        if tidx < P:
            tot = cutlass.Int32(0)
            for w in cutlass.range_constexpr(16):
                tot = tot + s_wc[(w, tidx)]
            counts[(cutlass.Int64(bidx), tidx)] = tot

    @cute.kernel
    def scatter_kernel(
        self,
        ei: cute.Tensor,
        counts: cute.Tensor,
        perm: cute.Tensor,
        passoff: cute.Tensor,
        E: cutlass.Int32,
        N: cutlass.Int32,
        num_blocks: cutlass.Int32,
    ):
        P = self.P
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        smem = SmemAllocator()
        s_wc = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((16, P), stride=(P, 1)), byte_alignment=16
        )
        s_wp = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((16, P), stride=(P, 1)), byte_alignment=16
        )
        s_tot = smem.allocate_tensor(cutlass.Int32, cute.make_layout((P,)), byte_alignment=16)
        s_pre = smem.allocate_tensor(cutlass.Int32, cute.make_layout((P,)), byte_alignment=16)
        s_base = smem.allocate_tensor(cutlass.Int32, cute.make_layout((P,)), byte_alignment=16)
        # 1. bucket bases: pass offset + prefix over preceding blocks
        if tidx < P:
            pre = cutlass.Int32(0)
            tot = cutlass.Int32(0)
            for c in cutlass.range(num_blocks):
                v = counts[(cutlass.Int64(c), tidx)]
                if c < bidx:
                    pre = pre + v
                tot = tot + v
            s_tot[tidx] = tot
            s_pre[tidx] = pre
        cute.arch.barrier()
        if tidx == 0:
            acc = cutlass.Int32(0)
            for bb in cutlass.range_constexpr(P):
                s_base[bb] = acc + s_pre[bb]
                if bidx == 0:
                    passoff[bb] = acc
                acc = acc + s_tot[bb]
            if bidx == 0:
                passoff[P] = acc
        cute.arch.barrier()
        running = []
        for bb in cutlass.range_constexpr(P):
            running.append(s_base[bb])  # noqa: PERF401 - Preserve qualified constexpr unrolling and shared loads.
        mask_lt = (cutlass.Int32(1) << lane) - 1
        N64 = cutlass.Int64(N)
        # 2. stable ranks: rounds in edge order (round-major, thread-minor)
        for j in cutlass.range_constexpr(PART_ROUNDS):
            r = bidx * PART_CHUNK + j * PART_THREADS + tidx
            b = cutlass.Int32(P)
            if r < E:
                src = ei[(0, cutlass.Int64(r))]
                b = cutlass.Int32((cutlass.Int64(src) * P) // N64)
            rank_w = cutlass.Int32(0)
            for bb in cutlass.range_constexpr(P):
                m = cute.arch.vote_ballot_sync(b == bb)
                if lane == 0:
                    s_wc[(warp, bb)] = cute.arch.popc(m)
                if b == bb:
                    rank_w = cute.arch.popc(m & mask_lt)
            cute.arch.barrier()
            if tidx < P:
                acc = cutlass.Int32(0)
                for w in cutlass.range_constexpr(16):
                    v = s_wc[(w, tidx)]
                    s_wp[(w, tidx)] = acc
                    acc = acc + v
                s_tot[tidx] = acc
            cute.arch.barrier()
            for bb in cutlass.range_constexpr(P):
                if b == bb:
                    perm[cutlass.Int64(running[bb] + s_wp[(warp, bb)] + rank_w)] = r
            for bb in cutlass.range_constexpr(P):
                running[bb] = running[bb] + s_tot[bb]
            cute.arch.barrier()

    @cute.jit
    def count(
        self,
        ei: cute.Tensor,
        counts: cute.Tensor,
        E: cutlass.Int32,
        N: cutlass.Int32,
        num_blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.count_kernel(ei, counts, E, N).launch(
            grid=(num_blocks, 1, 1), block=(PART_THREADS, 1, 1), stream=stream
        )

    @cute.jit
    def scatter(
        self,
        ei: cute.Tensor,
        counts: cute.Tensor,
        perm: cute.Tensor,
        passoff: cute.Tensor,
        E: cutlass.Int32,
        N: cutlass.Int32,
        num_blocks: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.scatter_kernel(ei, counts, perm, passoff, E, N, num_blocks).launch(
            grid=(num_blocks, 1, 1), block=(PART_THREADS, 1, 1), stream=stream
        )


def _stage_edge_ids(sE2, slot, sel_base, sel_cnt, perm, row, use_perm):
    """edge id of tile row `row` (clamped for invalid rows) -> sE2[slot, row]."""
    rc_t = cutlass.max(cutlass.min(row, sel_cnt - 1), 0)
    e_t = sel_base + rc_t
    if cutlass.const_expr(use_perm):
        e_t = perm[cutlass.Int64(e_t)]
    sE2[(slot, row)] = e_t


MAXK = 128  # max tile slots per CTA (SMEM tile table)


class FusedRadialWigner:
    """Persistent variant: one CTA per SM loops over tiles (static round robin); the group stream
    (forward radial, Wigner adjoint, radial dX) is continuous across tile boundaries."""

    def __init__(self, use_perm: bool, scale_source: bool = False, scale_grad_radial: bool = False):
        self.fp16 = cutlass.Float16
        self.f32 = cutlass.Float32
        self.use_perm = use_perm
        self.scale_source = scale_source
        self.scale_grad_radial = scale_grad_radial

    # ------------------------------------------------------------------ host
    @cute.jit
    def __call__(
        self,
        gm0: cute.Tensor,
        gm1: cute.Tensor,
        gm2: cute.Tensor,
        source: cute.Tensor,
        fw_big: cute.Tensor,
        fw_small: cute.Tensor,
        bias: cute.Tensor,
        bw_big: cute.Tensor,
        bw_small: cute.Tensor,
        wigner: cute.Tensor,
        x_full: cute.Tensor,
        edge_index: cute.Tensor,
        grad_x: cute.Tensor,
        grad_source: cute.Tensor,
        grad_wigner: cute.Tensor,
        perm: cute.Tensor,
        passoff: cute.Tensor,
        E: cutlass.Int32,
        N: cutlass.Int32,
        P: cutlass.Int32,
        num_tiles: cutlass.Int32,
        grid_n: cutlass.Int32,
        stream: cuda.CUstream,
        mSourceScale=None,
    ):
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            self.fp16,
            self.fp16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.f32,
            (1, 1, 1),
            (TILE_M, CH),
            warpgroup.OperandSource.RMEM,
        )
        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
        tiled_mma_z = sm90_utils.make_trivial_tiled_mma(
            self.fp16,
            self.fp16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.f32,
            (1, 1, 1),
            (TILE_M, CH),
            warpgroup.OperandSource.RMEM,
        )
        tiled_mma_z.set(warpgroup.Field.ACCUMULATE, False)
        # Preserve the shared-memory footprint while using descriptor-backed SS source tiles.
        a_cosize = TILE_M * A_PITCH

        b_layout_staged = sm90_utils.make_smem_layout_b(
            LayoutEnum.ROW_MAJOR, (TILE_M, CH, KB), self.fp16, STAGES
        )
        b_layout_1 = cute.slice_(b_layout_staged, (None, None, 0))

        op = (
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
            if CLUSTER_M > 1
            else cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        )
        tma_fb, tfb = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op, fw_big, b_layout_1, (CH, KB), num_multicast=CLUSTER_M
        )
        tma_fs, tfs = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op, fw_small, b_layout_1, (CH, KB), num_multicast=CLUSTER_M
        )
        tma_bb, tbb = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op, bw_big, b_layout_1, (CH, KB), num_multicast=CLUSTER_M
        )
        tma_bs, tbs = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op, bw_small, b_layout_1, (CH, KB), num_multicast=CLUSTER_M
        )

        b_cosize = cute.cosize(b_layout_staged)

        @cute.struct
        class SharedStorage:
            # 1024-aligned weight ring first; barriers last (no alignment padding ahead of the ring)
            sB0: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, b_cosize], 1024]
            sB1: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, b_cosize], 1024]
            sA0: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, a_cosize], 128]
            sA1: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, a_cosize], 128]
            sR: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, NR * TILE_M * R_PITCH], 16]
            sWig: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * 24], 16]
            sWig45: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * 32], 16]
            sBias: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, GROUPS * CH], 16]
            sGW: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, TILE_M * 13], 16]
            sEI: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * 2 * TILE_M], 16]
            sE: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * TILE_M], 16]
            sTile: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 2 * MAXK], 16]
            mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, STAGES * 2], 8]
            hbar: cute.struct.MemRange[cutlass.Int64, 2 * NR]
            sbar: cute.struct.MemRange[cutlass.Int64, 1]
            mbar_meta: cute.struct.MemRange[cutlass.Int64, 1]
            mbar_go: cute.struct.MemRange[cutlass.Int64, 1]
            mbar_pf_done: cute.struct.MemRange[cutlass.Int64, 1]
            mbar_m45: cute.struct.MemRange[cutlass.Int64, 1]
            mbar_retire: cute.struct.MemRange[cutlass.Int64, 1]

        self.shared_storage = SharedStorage

        self.kernel(
            tma_fb,
            tfb,
            tma_fs,
            tfs,
            tma_bb,
            tbb,
            tma_bs,
            tbs,
            gm0,
            gm1,
            gm2,
            source,
            mSourceScale,
            bias,
            wigner,
            x_full,
            edge_index,
            grad_x,
            grad_source,
            grad_wigner,
            perm,
            passoff,
            E,
            N,
            P,
            num_tiles,
            grid_n,
            tiled_mma,
            tiled_mma_z,
            b_layout_staged,
        ).launch(
            grid=(grid_n, 1, 1), block=(NUM_THREADS, 1, 1), cluster=(CLUSTER_M, 1, 1), stream=stream
        )

    # ---------------------------------------------------------------- device
    @cute.kernel
    def kernel(
        self,
        tma_fb: cute.CopyAtom,
        tfb: cute.Tensor,
        tma_fs: cute.CopyAtom,
        tfs: cute.Tensor,
        tma_bb: cute.CopyAtom,
        tbb: cute.Tensor,
        tma_bs: cute.CopyAtom,
        tbs: cute.Tensor,
        gm0: cute.Tensor,
        gm1: cute.Tensor,
        gm2: cute.Tensor,
        source: cute.Tensor,
        mSourceScale,
        bias: cute.Tensor,
        wigner: cute.Tensor,
        x_full: cute.Tensor,
        edge_index: cute.Tensor,
        grad_x: cute.Tensor,
        grad_source: cute.Tensor,
        grad_wigner: cute.Tensor,
        perm: cute.Tensor,
        passoff: cute.Tensor,
        E: cutlass.Int32,
        N: cutlass.Int32,
        P: cutlass.Int32,
        num_tiles: cutlass.Int32,
        grid_n: cutlass.Int32,
        tiled_mma: cute.TiledMma,
        tiled_mma_z: cute.TiledMma,
        b_layout_staged: cute.ComposedLayout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_fb)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_fs)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_bb)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_bs)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(tidx // 128)
        use_perm = self.use_perm

        # Every cluster member consumes the same weight stream length. Extra
        # round-robin slots have sel_cnt=0 and therefore produce no outputs.
        ntl = (num_tiles + grid_n - 1) // grid_n

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        if cutlass.const_expr(self.scale_grad_radial):
            sGradAmax = smem.allocate_tensor(
                self.f32, cute.make_layout((NR, TILE_M), stride=(TILE_M, 1)), byte_alignment=16
            )
        else:
            sGradAmax = None

        cta_layout_mnk = cute.make_layout((CLUSTER_M, 1, 1))
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank)
        b_mcast_mask = cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
        b_layout_1 = cute.slice_(b_layout_staged, (None, None, 0))
        tx_bytes = 2 * cute.size_in_bytes(self.fp16, b_layout_1)
        mainloop = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(),
            num_stages=STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, 4),
            tx_count=tx_bytes,
            cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        hbar = storage.hbar.data_ptr()
        sbar = storage.sbar.data_ptr()
        meta_bar = storage.mbar_meta.data_ptr()
        go_bar = storage.mbar_go.data_ptr()
        pf_done_bar = storage.mbar_pf_done.data_ptr()
        m45_bar = storage.mbar_m45.data_ptr()
        retire_bar = storage.mbar_retire.data_ptr()
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(NR):
                    cute.arch.mbarrier_init(hbar + i, 128)
                    cute.arch.mbarrier_init(hbar + NR + i, NWIG)
                cute.arch.mbarrier_init(sbar, 128)
                cute.arch.mbarrier_init(meta_bar, 64)
                cute.arch.mbarrier_init(go_bar, 128)
                cute.arch.mbarrier_init(pf_done_bar, 32)
                cute.arch.mbarrier_init(m45_bar, 64)
                cute.arch.mbarrier_init(retire_bar, NWIG)
        pipeline.pipeline_init_arrive(cluster_shape_mn=(CLUSTER_M, 1), is_relaxed=True)

        sB0 = storage.sB0.get_tensor(b_layout_staged.outer, swizzle=b_layout_staged.inner)
        sB1 = storage.sB1.get_tensor(b_layout_staged.outer, swizzle=b_layout_staged.inner)

        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        b_cta_crd = cluster_coord_mnk[0]
        gfb = cute.local_tile(tfb, (CH, KB), (None, None))
        gfs = cute.local_tile(tfs, (CH, KB), (None, None))
        gbb = cute.local_tile(tbb, (CH, KB), (None, None))
        gbs = cute.local_tile(tbs, (CH, KB), (None, None))
        tBsB0, tBgFB = cute.nvgpu.cpasync.tma_partition(
            tma_fb,
            b_cta_crd,
            b_cta_layout,
            cute.group_modes(sB0, 0, 2),
            cute.group_modes(gfb, 0, 2),
        )
        tBsB1, tBgFS = cute.nvgpu.cpasync.tma_partition(
            tma_fs,
            b_cta_crd,
            b_cta_layout,
            cute.group_modes(sB1, 0, 2),
            cute.group_modes(gfs, 0, 2),
        )
        _u0, tBgBB = cute.nvgpu.cpasync.tma_partition(
            tma_bb,
            b_cta_crd,
            b_cta_layout,
            cute.group_modes(sB0, 0, 2),
            cute.group_modes(gbb, 0, 2),
        )
        _u1, tBgBS = cute.nvgpu.cpasync.tma_partition(
            tma_bs,
            b_cta_crd,
            b_cta_layout,
            cute.group_modes(sB1, 0, 2),
            cute.group_modes(gbs, 0, 2),
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=(CLUSTER_M, 1))

        # ---- double-buffered per-tile metadata: edge ids (sE2), endpoint ids (sEI2), wigner coefficient slots (single buffer, 3-phase restaging)
        sE2 = cute.make_tensor(
            storage.sE.data_ptr(), cute.make_layout((2, TILE_M), stride=(TILE_M, 1))
        )
        sEI2 = cute.make_tensor(
            storage.sEI.data_ptr(), cute.make_layout((2, 2, TILE_M), stride=(2 * TILE_M, TILE_M, 1))
        )
        sWig03 = cute.make_tensor(
            storage.sWig.data_ptr(), cute.make_layout((TILE_M, 24), stride=(24, 1))
        )
        sWig45 = cute.make_tensor(
            storage.sWig45.data_ptr(),
            cute.make_layout((1, TILE_M, 32), stride=(TILE_M * 32, 32, 1)),
        )
        wig_v = cute.make_tensor(wigner.iterator, cute.make_layout((E, WW), stride=(WW, 1)))
        ei_v = cute.make_tensor(
            edge_index.iterator, cute.make_layout((2, E), stride=(cutlass.Int64(E), 1))
        )
        src16 = cute.make_tensor(
            source.iterator, cute.make_layout((E, (16, 8)), stride=(CH, (1, 16)))
        )
        # Canonical K_INTER: addr(m,k)=8*m+(k%8)+512*(k//8).
        a_ss_layout = cute.tile_to_shape(
            warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_INTER, self.fp16),
            (TILE_M, CH),
            order=(0, 1),
        )
        a16_layout = cute.make_layout(
            (TILE_M, ((8, 2), 8)), stride=(8, ((1, TILE_M * 8), TILE_M * 16))
        )
        sA0w = cute.make_tensor(storage.sA0.data_ptr(), a16_layout)
        sA1w = cute.make_tensor(storage.sA1.data_ptr(), a16_layout)
        p0f = cute.make_rmem_tensor((16,), self.fp16)
        p1f = cute.make_rmem_tensor((16,), self.fp16)
        # Shape-only aliases: each original 16-value copy becomes two contiguous eight-value blocks.
        p0w = cute.make_tensor(p0f.iterator, cute.make_layout((8, 2)))
        p1w = cute.make_tensor(p1f.iterator, cute.make_layout((8, 2)))

        # ---- tile table of this CTA: slot k -> (sel_base, sel_cnt) of tile bidx + k * grid_n (cnt 0: none / phantom)
        sTile = cute.make_tensor(
            storage.sTile.data_ptr(), cute.make_layout((MAXK, 2), stride=(2, 1))
        )
        if tidx < MAXK:
            tk = bidx + tidx * grid_n
            tb = cutlass.Int32(0)
            tc = cutlass.Int32(0)
            if tk < num_tiles:
                if cutlass.const_expr(use_perm):
                    cum = cutlass.Int32(0)
                    for pp_ in cutlass.range(P):
                        off0 = passoff[pp_]
                        off1 = passoff[pp_ + 1]
                        pcnt = off1 - off0
                        ptiles = (pcnt + TILE_M - 1) // TILE_M
                        tl = tk - cum
                        if tl >= 0 and tl < ptiles:
                            tb = off0 + TILE_M * tl
                            tc = cutlass.min(pcnt - TILE_M * tl, TILE_M)
                        cum = cum + ptiles
                else:
                    tb = tk * TILE_M
                    tc = cutlass.min(E - tb, TILE_M)
                    if tc <= 0:
                        tb = cutlass.Int32(0)
                        tc = cutlass.Int32(0)
            sTile[(tidx, 0)] = tb
            sTile[(tidx, 1)] = tc
        cute.arch.barrier()
        # tile slots 0 and 1 of this CTA -> edge ids
        if tidx < TILE_M:
            _stage_edge_ids(sE2, 0, sTile[(0, 0)], sTile[(0, 1)], perm, tidx, use_perm)
        elif tidx < 2 * TILE_M:
            _stage_edge_ids(sE2, 1, sTile[(1, 0)], sTile[(1, 1)], perm, tidx - TILE_M, use_perm)
        cute.arch.barrier()

        # ---- prologue: stage tile slot 0: fp32 source rows -> two scaled FP16 pieces (swizzled), coefficients, endpoint ids; bias
        prow = tidx // 8
        pseg = tidx % 8
        e_p = sE2[(0, prow)]
        frag16 = cute.make_rmem_tensor((16,), self.f32)
        cute.autovec_copy(src16[(cutlass.Int64(e_p), (None, pseg))], frag16)
        source_scale = self.f32(256.0)
        if cutlass.const_expr(self.scale_source):
            source_scale = mSourceScale[cutlass.Int64(e_p)]
        for i in cutlass.range_constexpr(16):
            v = frag16[i]
            q0, q1 = split_scaled_fp16(v, source_scale)
            p0f[i] = q0
            p1f[i] = q1
        cute.autovec_copy(p0w, sA0w[(prow, (None, pseg))])
        cute.autovec_copy(p1w, sA1w[(prow, (None, pseg))])
        cute.arch.fence_proxy("async.shared", space="cta")

        # coefficient slots of tile slot 0 (pairs 0..3 -> sWig03, pairs 4..5 -> sWig45[0]); pad zeros are written for
        # both pair-4/5 buffers here and never touched again (later staging copies only the valid values)
        for pp in cutlass.range_constexpr(6):
            for tt in cutlass.range_constexpr(len(PAIR_SPECS[pp]["terms"])):
                sidx = sum(len(PAIR_SPECS[qq]["terms"]) for qq in range(pp)) + tt
                if pseg == sidx % 8:
                    dd = PAIR_SPECS[pp]["d"]
                    kk_ = PAIR_SPECS[pp]["terms"][tt][2]
                    base_col = PAIR_SPECS[pp]["ws"] + kk_ * dd
                    for jx in cutlass.range_constexpr(8 if dd == 5 else 4):
                        if cutlass.const_expr(pp < 4):
                            if cutlass.const_expr(jx < dd):
                                sWig03[(prow, WIG_SLOTS[pp][tt] + jx)] = wig_v[
                                    (cutlass.Int64(e_p), base_col + jx)
                                ]
                            else:
                                sWig03[(prow, WIG_SLOTS[pp][tt] + jx)] = self.f32(0.0)
                        else:
                            if cutlass.const_expr(jx < dd):
                                sWig45[(0, prow, WIG_SLOTS[pp][tt] - 24 + jx)] = wig_v[
                                    (cutlass.Int64(e_p), base_col + jx)
                                ]
                            else:
                                sWig45[(0, prow, WIG_SLOTS[pp][tt] - 24 + jx)] = self.f32(0.0)
        if tidx < 2 * TILE_M:
            side_p = tidx // TILE_M
            r_p = tidx % TILE_M
            e_i = sE2[(0, r_p)]
            sEI2[(0, side_p, r_p)] = ei_v[(side_p, cutlass.Int64(e_i))].to(cutlass.Int32)

        sBias_flat = cute.make_tensor(
            storage.sBias.data_ptr(), cute.make_layout((GROUPS * CH,), stride=(1,))
        )
        for k in cutlass.range_constexpr(3):
            sBias_flat[tidx + 512 * k] = bias[tidx + 512 * k]
        cute.arch.barrier()

        if wg == 0:
            # ============================ TMA producer warpgroup ============================
            cute.arch.setmaxregister_decrease(PRODUCER_REGS)
            if warp_idx == 0:
                pstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
                started = cutlass.Int32(0)
                # one flat loop over (tile slot, group): weights of fwd(g) then bwd of the previous group in the stream
                # one flat loop over (tile slot, group) plus one trailing iteration for the last tile's bwd(11):
                # every pipeline-state mutation stays inside this single dynamic loop
                for Gi in cutlass.range(ntl * GROUPS + LAG):
                    k = Gi // GROUPS
                    g = Gi % GROUPS
                    cnt = cutlass.Int32(0)
                    if Gi < ntl * GROUPS:
                        cnt = cutlass.Int32(1)
                    if cnt > 0:
                        for s in cutlass.range_constexpr(CH // KB):
                            mainloop.producer_acquire(pstate)
                            bar = mainloop.producer_get_barrier(pstate)
                            cute.copy(
                                tma_fb,
                                tBgFB[(None, g, s)],
                                tBsB0[(None, pstate.index)],
                                tma_bar_ptr=bar,
                                mcast_mask=b_mcast_mask,
                            )
                            cute.copy(
                                tma_fs,
                                tBgFS[(None, g, s)],
                                tBsB1[(None, pstate.index)],
                                tma_bar_ptr=bar,
                                mcast_mask=b_mcast_mask,
                            )
                            mainloop.producer_commit(pstate)
                            pstate.advance()
                    # backward weights of stream group Gi - LAG (the last tile's groups 10, 11 in the trailing iterations)
                    if Gi >= LAG:
                        gd = (Gi - LAG) % GROUPS
                        for s in cutlass.range_constexpr(CH // KB):
                            mainloop.producer_acquire(pstate)
                            bar = mainloop.producer_get_barrier(pstate)
                            cute.copy(
                                tma_bb,
                                tBgBB[(None, gd, s)],
                                tBsB0[(None, pstate.index)],
                                tma_bar_ptr=bar,
                                mcast_mask=b_mcast_mask,
                            )
                            cute.copy(
                                tma_bs,
                                tBgBS[(None, gd, s)],
                                tBsB1[(None, pstate.index)],
                                tma_bar_ptr=bar,
                                mcast_mask=b_mcast_mask,
                            )
                            mainloop.producer_commit(pstate)
                            pstate.advance()
                    if cnt > 0:
                        if g == GROUPS - 1:
                            started = cutlass.Int32(1)
                mainloop.producer_tail(pstate)
            if cutlass.const_expr(GM_L2_PF_WARP):
                if warp_idx == 1:
                    # gm L2 prefetch warp, limited to tile transitions: once radial(11) of tile k is staged, the next
                    # tile's group-0 gm rows are pulled into L2 (the Wigner warps' first loads of a tile have no
                    # in-register lookahead). Steady-state groups rely on the Wigner warps' two-row load lookahead,
                    # keeping streamed gm lines out of L2 until their evict_first demand loads.
                    plane = tidx % 32
                    pgm0 = cute.make_tensor(
                        gm0.iterator,
                        cute.make_layout((E, 3, 2, (4, 8, 4)), stride=(768, 256, 128, (1, 4, 32))),
                    )
                    pgm1 = cute.make_tensor(
                        gm1.iterator,
                        cute.make_layout((E, 4, 2, (4, 8, 4)), stride=(1024, 256, 128, (1, 4, 32))),
                    )
                    pgm2 = cute.make_tensor(
                        gm2.iterator,
                        cute.make_layout((E, 2, 2, (4, 8, 4)), stride=(512, 256, 128, (1, 4, 32))),
                    )
                    pels0 = [sE2[(0, plane)], sE2[(0, plane + 32)]]
                    _prefetch_gm_group(pgm0, pgm1, pgm2, pels0, 0)
                    # Ack once per tile: MMA cannot recycle go_bar twice before
                    # this observer consumes its next phase.
                    cute.arch.mbarrier_arrive(pf_done_bar)
                    # one wait per tile transition on go_bar (the MMA arrives once per transition after staging
                    # radial(10); tile k+1's edge ids were staged at tile k's g == LAG - 1, before that)
                    for k in cutlass.range(ntl - 1):
                        cute.arch.mbarrier_wait(go_bar, k % 2)
                        nslot = (k + 1) % 2
                        pels = [sE2[(nslot, plane)], sE2[(nslot, plane + 32)]]
                        _prefetch_gm_group(pgm0, pgm1, pgm2, pels, 0)
                        cute.arch.mbarrier_arrive(pf_done_bar)
            if warp_idx >= 2:
                # metadata stager warps (64 threads): at radial(10) of tile k every Wigner warp is past group 7 (the
                # forward runs LAG groups ahead), so the pairs-0..3 slots and the other sEI buffer are dead; stage tile
                # k+1 there and publish through meta_bar (the MMA waits on it before releasing radial(0) of tile k+1).
                # The single pairs-4..5 buffer is restaged after tile k's group 11 and published through m45_bar.
                ts = tidx - 64  # 0..63: one tile row per thread
                gph = cutlass.Int32(0)
                for k in cutlass.range(ntl):
                    cnt = cutlass.Int32(1)
                    if cnt > 0:
                        if k + 1 < ntl:
                            cntn = cutlass.Int32(1)
                            if cntn > 0:
                                slot = k % 2
                                # the MMA signals go_bar once per tile transition right after staging radial(10)
                                cute.arch.mbarrier_wait(go_bar, gph)
                                gph = gph ^ 1
                                e_n = sE2[(1 - slot, ts)]
                                sEI2[(1 - slot, 0, ts)] = ei_v[(0, cutlass.Int64(e_n))].to(
                                    cutlass.Int32
                                )
                                sEI2[(1 - slot, 1, ts)] = ei_v[(1, cutlass.Int64(e_n))].to(
                                    cutlass.Int32
                                )
                                for pp in cutlass.range_constexpr(6):
                                    for tt in cutlass.range_constexpr(len(PAIR_SPECS[pp]["terms"])):
                                        dd = PAIR_SPECS[pp]["d"]
                                        kk_ = PAIR_SPECS[pp]["terms"][tt][2]
                                        base_col = PAIR_SPECS[pp]["ws"] + kk_ * dd
                                        for jx in cutlass.range_constexpr(dd):
                                            if cutlass.const_expr(pp < 4):
                                                sWig03[(ts, WIG_SLOTS[pp][tt] + jx)] = wig_v[
                                                    (cutlass.Int64(e_n), base_col + jx)
                                                ]
                                cute.arch.mbarrier_arrive(meta_bar)
                                # single pairs-4..5 buffer: restage once every Wigner warp has retired tile k's
                                # group 11 (its final, deferred arrival); tile k+1 reads it from group 8 on
                                # Dedicated retirement cannot be overtaken: the next tile needs this m45
                                # publication before reaching its own retirement event.
                                cute.arch.mbarrier_wait(retire_bar, k % 2)
                                for pp in cutlass.range_constexpr(4, 6):
                                    for tt in cutlass.range_constexpr(len(PAIR_SPECS[pp]["terms"])):
                                        dd = PAIR_SPECS[pp]["d"]
                                        kk_ = PAIR_SPECS[pp]["terms"][tt][2]
                                        base_col = PAIR_SPECS[pp]["ws"] + kk_ * dd
                                        for jx in cutlass.range_constexpr(dd):
                                            sWig45[(0, ts, WIG_SLOTS[pp][tt] - 24 + jx)] = wig_v[
                                                (cutlass.Int64(e_n), base_col + jx)
                                            ]
                                cute.arch.mbarrier_arrive(m45_bar)
        elif wg == 1:
            # ============================ MMA warpgroup ============================
            cute.arch.setmaxregister_increase(MMA_REGS)
            tiled_mma_z.set(warpgroup.Field.ACCUMULATE, False)
            tid_wg = tidx % 128
            warp_in_wg = tid_wg // 32
            lane = tid_wg % 32
            q = lane % 4
            kk = lane // 4

            thr = tiled_mma.get_slice(tid_wg)
            tRrB0 = tiled_mma.make_fragment_B(thr.partition_B(sB0))
            tRrB1 = tiled_mma.make_fragment_B(thr.partition_B(sB1))
            # Only radial recompute reads A through SS descriptors; dX remains RS.
            radial_mma = sm90_utils.make_trivial_tiled_mma(
                self.fp16,
                self.fp16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.f32,
                (1, 1, 1),
                (TILE_M, CH),
                warpgroup.OperandSource.SMEM,
            )
            radial_mma.set(warpgroup.Field.ACCUMULATE, tiled_mma.get(warpgroup.Field.ACCUMULATE))
            radial_mma_z = sm90_utils.make_trivial_tiled_mma(
                self.fp16,
                self.fp16,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.f32,
                (1, 1, 1),
                (TILE_M, CH),
                warpgroup.OperandSource.SMEM,
            )
            radial_mma_z.set(warpgroup.Field.ACCUMULATE, False)
            radial_thr = radial_mma.get_slice(tid_wg)
            sA0s = storage.sA0.get_tensor(a_ss_layout.outer, swizzle=a_ss_layout.inner)
            sA1s = storage.sA1.get_tensor(a_ss_layout.outer, swizzle=a_ss_layout.inner)
            tAr0 = radial_mma.make_fragment_A(radial_thr.partition_A(sA0s))
            tAr1 = radial_mma.make_fragment_A(radial_thr.partition_A(sA1s))

            acc_shape = thr.partition_shape_C((TILE_M, CH))
            acc_r = cute.make_rmem_tensor(acc_shape, self.f32)
            acc_g = cute.make_rmem_tensor(acc_shape, self.f32)
            fA_layout = cute.make_layout(((2, 2, 2), 1, 2), stride=((1, 2, 4), 0, 8))
            fA0 = cute.make_rmem_tensor_like(fA_layout, self.fp16)
            fA1 = cute.make_rmem_tensor_like(fA_layout, self.fp16)
            fr16 = cute.make_rmem_tensor((16,), self.f32)

            rowl0 = warp_in_wg * 16 + kk
            rowl1 = rowl0 + 8

            sR_acc = cute.make_tensor(
                storage.sR.data_ptr(),
                cute.make_layout(
                    (NR, TILE_M, (2, 4, 16)), stride=(TILE_M * R_PITCH, R_PITCH, (1, 2, 8))
                ),
            )
            sBias_acc = cute.make_tensor(
                storage.sBias.data_ptr(),
                cute.make_layout((GROUPS, (2, 4, 16)), stride=(CH, (1, 2, 8))),
            )
            gs_v = cute.make_tensor(
                grad_source.iterator, cute.make_layout((E, (2, 4, 16)), stride=(CH, (1, 2, 8)))
            )

            acc_g.fill(0.0)

            rstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
            lstate = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)

            sph = cutlass.Int32(0)  # phase of the warpgroup staging mbarrier
            mph = cutlass.Int32(0)  # phase of the metadata mbarrier
            Gm = cutlass.Int32(0)  # running group counter (radial staging buffers / handoff phases)
            started = cutlass.Int32(0)
            # previous tile's epilogue state (rows / validity of the tile whose dX(11) is still pending)
            e0p = cutlass.Int32(0)
            e1p = cutlass.Int32(0)
            cntp = cutlass.Int32(0)
            source_factor0 = self.f32(PRODUCT_UNSCALE)
            source_factor1 = self.f32(PRODUCT_UNSCALE)
            for Gi in cutlass.range(ntl * GROUPS + LAG):
                k = Gi // GROUPS
                g = Gi % GROUPS
                cnt = cutlass.Int32(0)
                act = cutlass.Int32(0)
                if Gi < ntl * GROUPS:
                    cnt = sTile[(k, 1)]
                    act = cutlass.Int32(1)
                slot = k % 2
                if act > 0:
                    if cutlass.const_expr(self.scale_source):
                        if g == 0:
                            source_edge0 = sTile[(k, 0)] + cutlass.max(
                                cutlass.min(rowl0, cnt - 1), 0
                            )
                            source_edge1 = sTile[(k, 0)] + cutlass.max(
                                cutlass.min(rowl1, cnt - 1), 0
                            )
                            if cutlass.const_expr(use_perm):
                                source_edge0 = perm[cutlass.Int64(source_edge0)]
                                source_edge1 = perm[cutlass.Int64(source_edge1)]
                            source_scale0 = mSourceScale[cutlass.Int64(source_edge0)]
                            source_scale1 = mSourceScale[cutlass.Int64(source_edge1)]
                            source_factor0 = row_unscale_factor(source_scale0)
                            source_factor1 = row_unscale_factor(source_scale1)
                    # The dX of the stream group NR back retired before this
                    # iteration; this radial slot is now owned by the MMA warpgroup.
                    buf = Gm % NR
                    # ================= forward radial GEMM of group g: acc_r = scaled_source @ W_fwd[g]
                    # SS mode reads the same pre-split FP16 source values directly from canonical SMEM.
                    # BK32 RN order and every original pipeline wait/release remain unchanged.
                    acc_total = cute.make_rmem_tensor(acc_shape, self.f32)
                    acc_total.fill(0.0)
                    for kp in cutlass.range_constexpr(4):
                        kb = 2 * kp
                        kk2 = kb % KPS
                        if cutlass.const_expr(kk2 == 0):
                            mainloop.consumer_wait(rstate)
                        st = rstate.index
                        warpgroup.fence()
                        _three_products_ss(
                            radial_mma,
                            radial_mma_z,
                            acc_r,
                            kb,
                            st,
                            kk2,
                            tAr0,
                            tAr1,
                            tRrB0,
                            tRrB1,
                            kb % 2 == 0,
                        )
                        _three_products_ss(
                            radial_mma,
                            radial_mma_z,
                            acc_r,
                            kb + 1,
                            st,
                            kk2 + 1,
                            tAr0,
                            tAr1,
                            tRrB0,
                            tRrB1,
                            False,
                        )
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)
                        add_partial(acc_total, acc_r)
                        if cutlass.const_expr(kk2 + 1 == KPS - 1):
                            rstate.advance()
                            mainloop.consumer_release(lstate)
                            lstate.advance()
                    warpgroup.wait_group(0)
                    if cutlass.const_expr(self.scale_source):
                        rescale_rows(acc_total, source_factor0, source_factor1)
                    else:
                        acc_total.store(acc_total.load() * self.f32(PRODUCT_UNSCALE))
                    _store_radial(sR_acc, sBias_acc, acc_total, buf, g, rowl0, rowl1, q)
                    if g == 0:
                        if started == 1:
                            # tile k's metadata (staged by the producer stager warps) must be visible before radial(0)
                            cute.arch.mbarrier_wait(meta_bar, mph)
                            mph = mph ^ 1
                    cute.arch.mbarrier_arrive(hbar + buf)
                    if g == GROUPS - 2:
                        # every Wigner warp is past group 7 once radial(10) is staged: let the stagers prepare tile k+1
                        if k + 1 < ntl:
                            cntn2 = cutlass.Int32(1)
                            if cntn2 > 0:
                                if cutlass.const_expr(GM_L2_PF_WARP):
                                    cute.arch.mbarrier_wait(pf_done_bar, k % 2)
                                cute.arch.mbarrier_arrive(go_bar)
                    if g == GROUPS - 1:
                        # ---- stage the next tile's source pieces into sA (all WGMMA reads of sA have retired);
                        #      the edge id is derived from the tile table, so no cross-thread SMEM dependency
                        if k + 1 < ntl:
                            cntn = sTile[(k + 1, 1)]
                            if k + 1 < ntl:
                                srow = tid_wg // 2
                                shalf = tid_wg % 2
                                basen = sTile[(k + 1, 0)]
                                e_n = basen + cutlass.max(cutlass.min(srow, cntn - 1), 0)
                                if cutlass.const_expr(use_perm):
                                    e_n = perm[cutlass.Int64(e_n)]
                                next_source_scale = self.f32(256.0)
                                if cutlass.const_expr(self.scale_source):
                                    next_source_scale = mSourceScale[cutlass.Int64(e_n)]
                                for c4 in cutlass.range_constexpr(4):
                                    pseg2 = 4 * shalf + c4
                                    cute.autovec_copy(
                                        src16[(cutlass.Int64(e_n), (None, pseg2))], fr16
                                    )
                                    for i in cutlass.range_constexpr(16):
                                        v = fr16[i]
                                        q0, q1 = split_scaled_fp16(v, next_source_scale)
                                        p0f[i] = q0
                                        p1f[i] = q1
                                    cute.autovec_copy(p0w, sA0w[(srow, (None, pseg2))])
                                    cute.autovec_copy(p1w, sA1w[(srow, (None, pseg2))])
                                cute.arch.fence_proxy("async.shared", space="cta")
                # ================= radial dX GEMM of stream group Gi - LAG (fwd ran LAG groups ahead into the
                #   third radial buffer; the trailing iterations run dX(10), dX(11) of the last tile)
                if Gi >= LAG:
                    Gd = Gi - LAG
                    bufd = Gd % NR
                    phd = (Gd // NR) % 2
                    cute.arch.mbarrier_wait(hbar + NR + bufd, phd)
                    sRd = sR_acc[(bufd, None, None)]
                    grad_row_scales = None
                    if cutlass.const_expr(self.scale_grad_radial):
                        # Derive each S once after the existing gradient-ready wait.
                        # All K16 splits in this group reuse the same two scalars.
                        grad_scale0, grad_scale1 = _load_grad_row_scale_pair(
                            sGradAmax,
                            bufd,
                            warp_in_wg,
                            lane,
                            kk,
                        )
                        grad_factor0 = row_unscale_factor(grad_scale0)
                        grad_factor1 = row_unscale_factor(grad_scale1)
                        grad_row_scales = (grad_scale0, grad_scale1)
                    for k16 in cutlass.range_constexpr(KPS):
                        kb = 0 * KPS + k16
                        kk2 = k16
                        if cutlass.const_expr(k16 == 0):
                            mainloop.consumer_wait(rstate)
                        par = k16 % 2
                        st = rstate.index
                        if cutlass.const_expr(k16 % 2 == 0):
                            # Prepare both K16 operands without changing issue boundaries.
                            for rp in cutlass.range_constexpr(2):
                                _split_kblock(
                                    sRd,
                                    rowl0,
                                    rowl1,
                                    q,
                                    kb + rp,
                                    rp,
                                    fA0,
                                    fA1,
                                    self.f32,
                                    grad_row_scales,
                                )
                            warpgroup.fence()
                        _three_products(
                            tiled_mma,
                            tiled_mma_z,
                            acc_r,
                            par,
                            st,
                            kk2,
                            fA0,
                            fA1,
                            tRrB0,
                            tRrB1,
                            k16 % 2 == 0,
                        )
                        warpgroup.commit_group()
                        if cutlass.const_expr(k16 == KPS - 1):
                            rstate.advance()
                        if cutlass.const_expr(k16 % 2 == 1):
                            warpgroup.wait_group(0)
                            if cutlass.const_expr(self.scale_grad_radial):
                                add_scaled_partial(acc_g, acc_r, grad_factor0, grad_factor1)
                            else:
                                add_partial(acc_g, acc_r)
                    for bk_stage in cutlass.range(1, CH // KB, unroll=1):
                        for k16 in cutlass.range_constexpr(KPS):
                            kb = bk_stage * KPS + k16
                            kk2 = k16
                            if cutlass.const_expr(k16 == 0):
                                mainloop.consumer_wait(rstate)
                            par = k16 % 2
                            st = rstate.index
                            if cutlass.const_expr(k16 % 2 == 0):
                                # Prepare both K16 operands without changing issue boundaries.
                                for rp in cutlass.range_constexpr(2):
                                    _split_kblock(
                                        sRd,
                                        rowl0,
                                        rowl1,
                                        q,
                                        kb + rp,
                                        rp,
                                        fA0,
                                        fA1,
                                        self.f32,
                                        grad_row_scales,
                                    )
                                warpgroup.fence()
                            _three_products(
                                tiled_mma,
                                tiled_mma_z,
                                acc_r,
                                par,
                                st,
                                kk2,
                                fA0,
                                fA1,
                                tRrB0,
                                tRrB1,
                                k16 % 2 == 0,
                            )
                            warpgroup.commit_group()
                            if cutlass.const_expr(k16 == KPS - 1):
                                rstate.advance()
                            if cutlass.const_expr(k16 % 2 == 1):
                                warpgroup.wait_group(0)
                                if cutlass.const_expr(self.scale_grad_radial):
                                    add_scaled_partial(acc_g, acc_r, grad_factor0, grad_factor1)
                                else:
                                    add_partial(acc_g, acc_r)
                            else:
                                warpgroup.wait_group(1)
                                if cutlass.const_expr(k16 == 0):
                                    mainloop.consumer_release(lstate)
                                    lstate.advance()
                    warpgroup.wait_group(0)
                    mainloop.consumer_release(lstate)
                    lstate.advance()
                    if g == LAG - 1:
                        # ---- epilogue of the previous tile: grad_source rows, reset accumulator,
                        #      and stage the edge ids of tile slot k+1 (buffer slot of the previous tile is free)
                        if cutlass.const_expr(not self.scale_grad_radial):
                            acc_g.store(acc_g.load() * self.f32(PRODUCT_UNSCALE))
                        for j in cutlass.range_constexpr(16):
                            if rowl0 < cntp:
                                cute.autovec_copy(
                                    acc_g[((None, 0, j), 0, 0)],
                                    gs_v[(cutlass.Int64(e0p), (None, q, j))],
                                )
                            if rowl1 < cntp:
                                cute.autovec_copy(
                                    acc_g[((None, 1, j), 0, 0)],
                                    gs_v[(cutlass.Int64(e1p), (None, q, j))],
                                )
                        acc_g.fill(0.0)
                        if act > 0:
                            if k + 1 < ntl:
                                if tid_wg < TILE_M:
                                    _stage_edge_ids(
                                        sE2,
                                        1 - slot,
                                        sTile[(k + 1, 0)],
                                        sTile[(k + 1, 1)],
                                        perm,
                                        tid_wg,
                                        use_perm,
                                    )
                if act > 0:
                    if g == GROUPS - 1:
                        # this tile's epilogue rows (its dX(11) runs at the next tile's g == 0 or in the trailing iteration)
                        e0p = sE2[(slot, rowl0)]
                        e1p = sE2[(slot, rowl1)]
                        cntp = cnt
                        started = cutlass.Int32(1)
                        # Publish next-tile sA and retire this tile's sE reads
                        # together. All MMA warps must save their endpoint rows
                        # before any warp can recycle that sE slot at next g=0.
                        cute.arch.mbarrier_arrive(sbar)
                        cute.arch.mbarrier_wait(sbar, sph)
                        sph = sph ^ 1
                    Gm = Gm + 1
        else:
            # ============================ Wigner adjoint warpgroups ============================
            cute.arch.setmaxregister_increase(WIG_REGS)
            tw = tidx - 256  # 0..255
            w8 = cute.arch.make_warp_uniform(tw // 32)  # warp 0..7 : owns rows 8*w8 .. 8*w8+7
            lane = tw % 32  # owns channels 4*lane .. 4*lane+3

            gm0_r = cute.make_tensor(
                gm0.iterator, cute.make_layout((E, 3, 2, (4, 32)), stride=(768, 256, 128, (1, 4)))
            )
            gm1_r = cute.make_tensor(
                gm1.iterator, cute.make_layout((E, 4, 2, (4, 32)), stride=(1024, 256, 128, (1, 4)))
            )
            gm2_r = cute.make_tensor(
                gm2.iterator, cute.make_layout((E, 2, 2, (4, 32)), stride=(512, 256, 128, (1, 4)))
            )
            x_r = cute.make_tensor(
                x_full.iterator,
                cute.make_layout((N, FULL_ROWS, (4, 32)), stride=(FULL_ROWS * CH, CH, (1, 4))),
            )
            gx_r = cute.make_tensor(
                grad_x.iterator,
                cute.make_layout((N, FULL_ROWS, (4, 32)), stride=(FULL_ROWS * CH, CH, (1, 4))),
            )
            gw_v = cute.make_tensor(grad_wigner.iterator, cute.make_layout((E, WW), stride=(WW, 1)))
            sR_row = cute.make_tensor(
                storage.sR.data_ptr(),
                cute.make_layout((NR, TILE_M, (4, 32)), stride=(TILE_M * R_PITCH, R_PITCH, (1, 4))),
            )
            # An alias of the same allocation, with the ring and row axes flattened.
            sR_flat = cute.make_tensor(
                storage.sR.data_ptr(),
                cute.make_layout((NR * TILE_M, (4, 32)), stride=(R_PITCH, (1, 4))),
            )
            sWig03_t = cute.make_tensor(
                storage.sWig.data_ptr(), cute.make_layout((TILE_M, (4, 6)), stride=(24, (1, 4)))
            )
            sWig45_t = cute.make_tensor(
                storage.sWig45.data_ptr(),
                cute.make_layout((1, TILE_M, (4, 8)), stride=(TILE_M * 32, 32, (1, 4))),
            )
            sGW = cute.make_tensor(
                storage.sGW.data_ptr(), cute.make_layout((TILE_M, 10), stride=(13, 1))
            )
            sBias_w = cute.make_tensor(
                storage.sBias.data_ptr(), cute.make_layout((GROUPS, (4, 32)), stride=(CH, (1, 4)))
            )
            bias4 = cute.make_rmem_tensor((4,), self.f32)
            # Native policies retain the L2 eviction priorities.
            pol_red = None
            if cutlass.const_expr(RED_EVICT_LAST):
                pol_red = make_l2_policy("evict_last")
            pol_gm = None
            if cutlass.const_expr(GM_CG):
                pol_gm = make_l2_policy("evict_first")
            row0 = 8 * w8
            xA = []
            xB = []
            for jx in cutlass.range_constexpr(XMAX):
                xA.append(cute.make_rmem_tensor((4,), self.f32))
                xB.append(cute.make_rmem_tensor((4,), self.f32))
            dxacc = []
            for jx in cutlass.range_constexpr(XMAX):
                dxacc.append(cute.make_rmem_tensor((4,), self.f32))  # noqa: PERF401 - Preserve qualified constexpr register-tensor construction.
            gmA = [cute.make_rmem_tensor((4,), self.f32), cute.make_rmem_tensor((4,), self.f32)]
            gmB = [cute.make_rmem_tensor((4,), self.f32), cute.make_rmem_tensor((4,), self.f32)]
            rf = cute.make_rmem_tensor((4,), self.f32)
            grf = cute.make_rmem_tensor((4,), self.f32)
            if cutlass.const_expr(self.scale_grad_radial):
                # Two scalars, reused for every constexpr hh=0/1 pair.
                grad_amax_pair = cute.make_rmem_tensor((2,), self.f32)
                grad_amax_pairs = cute.make_tensor(
                    sGradAmax.iterator,
                    cute.make_layout((NR, (2, TILE_M // 2)), stride=(TILE_M, (1, 2))),
                )
            runst = cute.make_rmem_tensor((2,), cutlass.Int32)  # [run node, run valid]
            # node id of the row each register slot currently holds, carried from the prefetch so the
            # row start needs no sEI/sE re-read + warp-uniform shuffle on its critical path
            nx_node = cute.make_rmem_tensor((2,), cutlass.Int32)

            Gw = cutlass.Int32(0)
            for k in cutlass.range(ntl):
                sel_cnt = sTile[(k, 1)]
                if k < ntl:
                    # Acquire current-tile metadata before endpoint preloads.
                    cute.arch.mbarrier_wait(hbar + (Gw % NR), (Gw // NR) % 2)
                    slot = k % 2
                    sE_t = sE2[(slot, None)]
                    sEI_t = sEI2[(slot, None, None)]
                    sWig45_s = sWig45_t[(0, None, None)]  # single buffer, restaged after tile k-1
                    # gm and x of the tile's first two rows (pair 0, source side) -> both register slots
                    spec0 = PAIR_SPECS[0]
                    gv0 = _gm_view(gm0_r, gm1_r, gm2_r, spec0["terms"][0][0])
                    _gm_load(gv0, spec0["terms"], sE_t[row0], 0, lane, gmA, pol_gm)
                    _gm_load(gv0, spec0["terms"], sE_t[row0 + 1], 0, lane, gmB, pol_gm)
                    node_first = cute.arch.make_warp_uniform(sEI_t[(0, row0)])
                    nx_node[0] = node_first
                    # A tile starts in band 0; the preceding tile ended in band 4.
                    _x_load(x_r, node_first, spec0["x0"], spec0["d"], lane, xA)
                    node_second = cute.arch.make_warp_uniform(sEI_t[(0, row0 + 1)])
                    nx_node[1] = node_second
                    _x_load(x_r, node_second, spec0["x0"], spec0["d"], lane, xB)

                    for p in cutlass.range_constexpr(6):
                        if cutlass.const_expr(p == 4):
                            if k > 0:
                                cute.arch.mbarrier_wait(m45_bar, (k - 1) % 2)
                        spec = PAIR_SPECS[p]
                        d = spec["d"]
                        x0 = spec["x0"]
                        ws = spec["ws"]
                        terms = spec["terms"]
                        nterms = len(terms)
                        nv = nterms * d
                        order = sorted(range(nterms), key=lambda tq: terms[tq][2])
                        owners2 = _red_owner(2 * nv)
                        owner_mask2 = 0
                        for _v, _l in owners2.items():  # noqa: PERF102 - Preserve qualified trace-time ownership traversal.
                            owner_mask2 |= 1 << _l
                        rplan2 = _red_plan(2 * nv)
                        gv = _gm_view(gm0_r, gm1_r, gm2_r, terms[0][0])
                        spec_n = PAIR_SPECS[p + 1] if p < 5 else PAIR_SPECS[p]
                        gv_n = _gm_view(gm0_r, gm1_r, gm2_r, spec_n["terms"][0][0])
                        wsel = cute.make_rmem_tensor((nterms, (4, 2 if d == 5 else 1)), self.f32)
                        gwpA = cute.make_rmem_tensor((nterms, d), self.f32)
                        gwpB = cute.make_rmem_tensor((nterms, d), self.f32)
                        if cutlass.const_expr(nterms == 1):
                            gwp4 = [cute.make_rmem_tensor((nterms, d), self.f32) for _r in range(4)]
                            owners4 = _red_owner(4 * nv)
                            owner_mask4 = 0
                            for _v, _l in owners4.items():  # noqa: PERF102
                                owner_mask4 |= 1 << _l
                            rplan4 = _red_plan(4 * nv)

                        for side in cutlass.range(2):
                            g = 2 * p + side
                            Gc = Gw + g
                            buf = Gc % NR
                            ph = (Gc // NR) % 2
                            runst[1] = cutlass.Int32(0)
                            cute.autovec_copy(
                                sBias_w[(g, (None, lane))], bias4
                            )  # fused bias of group g (this lane's 4 channels)
                            cute.arch.mbarrier_wait(hbar + buf, ph)
                            if cutlass.const_expr(nterms == 1):
                                for iq in cutlass.range(2):
                                    for ii2 in cutlass.range_constexpr(2):
                                        ii = 2 * iq + ii2
                                        for hh in cutlass.range_constexpr(2):
                                            gwp_cur = gwp4[2 * ii2 + hh]
                                            if cutlass.const_expr(hh == 0):
                                                xcur = xA
                                                gm_cur = gmA
                                            else:
                                                xcur = xB
                                                gm_cur = gmB
                                            i = 2 * ii + hh
                                            rl = row0 + i
                                            valid = rl < sel_cnt
                                            node = nx_node[hh]
                                            in_side = ii < 3
                                            # endpoint / edge ids of row i+2 (or the next side's first rows): issued before
                                            # this row's math so the shared-memory latency is off the next-load critical path
                                            rl2 = (rl + 2) if in_side else (row0 + hh)
                                            nside2 = side if in_side else (1 - side)
                                            node2 = cute.arch.make_warp_uniform(
                                                sEI_t[(nside2, rl2)]
                                            )
                                            el2 = sE_t[rl2]

                                            for tt in cutlass.range_constexpr(nterms):
                                                for q4 in cutlass.range_constexpr(
                                                    2 if d == 5 else 1
                                                ):
                                                    if cutlass.const_expr(p < 4):
                                                        cute.autovec_copy(
                                                            sWig03_t[
                                                                (
                                                                    rl,
                                                                    (
                                                                        None,
                                                                        WIG_SLOTS[p][tt] // 4 + q4,
                                                                    ),
                                                                )
                                                            ],
                                                            wsel[(tt, (None, q4))],
                                                        )
                                                    else:
                                                        cute.autovec_copy(
                                                            sWig45_s[
                                                                (
                                                                    rl,
                                                                    (
                                                                        None,
                                                                        (WIG_SLOTS[p][tt] - 24) // 4
                                                                        + q4,
                                                                    ),
                                                                )
                                                            ],
                                                            wsel[(tt, (None, q4))],
                                                        )
                                            cute.autovec_copy(
                                                _wigner_radial_row(
                                                    sR_row, sR_flat, buf, rl, lane, p
                                                ),
                                                rf,
                                            )
                                            for b4 in cutlass.range_constexpr(4):
                                                rf[b4] = (
                                                    rf[b4] + bias4[b4]
                                                )  # radial = accumulator + bias (identical fp32 add)
                                            same = (
                                                runst[1] if runst[0] == node else cutlass.Int32(0)
                                            )
                                            same = same if valid else cutlass.Int32(0)
                                            if same == 0:
                                                if runst[1] == 1:
                                                    _deposit(
                                                        gx_r, runst[0], x0, d, lane, dxacc, pol_red
                                                    )
                                            _wig_row_dynamic(
                                                rf,
                                                tuple(gm_cur),
                                                tuple(xcur),
                                                wsel,
                                                gwp_cur,
                                                grf,
                                                tuple(dxacc),
                                                tuple(terms),
                                                tuple(order),
                                                d,
                                                same == 1,
                                            )
                                            # Publish this row before unrelated next-row input loads. On the final row,
                                            # all of this warp's grad_radial writes are complete, so dX may proceed
                                            # while Wigner prefetches the next group and finishes its reductions.
                                            if cutlass.const_expr(self.scale_grad_radial):
                                                _publish_grad_amax_pair(
                                                    grf,
                                                    grad_amax_pair,
                                                    grad_amax_pairs,
                                                    buf,
                                                    4 * w8 + ii,
                                                    lane,
                                                    hh,
                                                )
                                            cute.autovec_copy(
                                                grf,
                                                _wigner_radial_row(
                                                    sR_row, sR_flat, buf, rl, lane, p
                                                ),
                                            )
                                            if cutlass.const_expr(hh == 1):
                                                if ii == 3:
                                                    # Keep g11's existing arrival until all
                                                    # old-tile edge-ID reads have retired.
                                                    if g != GROUPS - 1:
                                                        cute.arch.mbarrier_arrive(hbar + NR + buf)
                                            # ---- loads for row i+2 into the slots this row's math just consumed
                                            if in_side:
                                                if node2 != node:
                                                    _x_load(x_r, node2, x0, d, lane, xcur)
                                                _gm_load(gv, terms, el2, side, lane, gm_cur, pol_gm)
                                            else:
                                                if side == 0:
                                                    if node2 != node:
                                                        _x_load(x_r, node2, x0, d, lane, xcur)
                                                    _gm_load(
                                                        gv, terms, el2, 1, lane, gm_cur, pol_gm
                                                    )
                                                else:
                                                    if cutlass.const_expr(p < 5):
                                                        # Only p4 -> p5 retains the same feature band.
                                                        if cutlass.const_expr(spec_n["x0"] != x0):
                                                            _x_load(
                                                                x_r,
                                                                node2,
                                                                spec_n["x0"],
                                                                spec_n["d"],
                                                                lane,
                                                                xcur,
                                                            )
                                                        else:
                                                            if node2 != node:
                                                                _x_load(
                                                                    x_r,
                                                                    node2,
                                                                    spec_n["x0"],
                                                                    spec_n["d"],
                                                                    lane,
                                                                    xcur,
                                                                )
                                                        _gm_load(
                                                            gv_n,
                                                            spec_n["terms"],
                                                            el2,
                                                            0,
                                                            lane,
                                                            gm_cur,
                                                            pol_gm,
                                                        )
                                            nx_node[hh] = node2

                                            runst[0] = node
                                            runst[1] = (
                                                cutlass.Int32(1) if valid else cutlass.Int32(0)
                                            )

                                    # ---- joint grad_wigner reduction of rows 4iq .. 4iq+3: one lane-halving tree over 4*nv values
                                    rlA = row0 + 4 * iq
                                    cur = []
                                    for rr in cutlass.range_constexpr(4):
                                        for jx in cutlass.range_constexpr(d):
                                            cur.append(gwp4[rr][(0, jx)])  # noqa: PERF401
                                    for rsi in cutlass.range_constexpr(5):
                                        ro, rn, rh = rplan4[rsi]
                                        if cutlass.const_expr(rn == 1):
                                            rv0 = cur[0]
                                            cur = [rv0 + cute.arch.shuffle_sync_bfly(rv0, ro)]
                                        else:
                                            rbit = (lane & ro) != 0
                                            nxt = []
                                            for rk in cutlass.range_constexpr(rh):
                                                rlo = _pad_get(cur, rk, self.f32)
                                                rhi = _pad_get(cur, rh + rk, self.f32)
                                                rsend = rlo if rbit else rhi
                                                rkeep = rhi if rbit else rlo
                                                rrecv = cute.arch.shuffle_sync_bfly(rsend, ro)
                                                nxt.append(rkeep + rrecv)
                                            cur = nxt
                                    tot = cur[0]
                                    is_owner = ((cutlass.Int32(owner_mask4) >> lane) & 1) == 1
                                    # The first two butterfly splits select one of four rows.
                                    rsel = (lane >> 3) & 3
                                    if cutlass.const_expr(d == 1):
                                        lidx = cutlass.Int32(0)
                                    elif cutlass.const_expr(d == 3):
                                        lidx = (lane >> 1) & 3
                                    else:
                                        lidx = (lane & 7) - ((lane >> 2) & 1)
                                    rl_o = rlA + rsel
                                    gcol = ws + terms[0][2] * d + lidx
                                    if is_owner:
                                        if rl_o < sel_cnt:
                                            if side == 0:
                                                sGW[(rl_o, lidx)] = tot
                                            else:
                                                gw_v[(cutlass.Int64(sE_t[rl_o]), gcol)] = (
                                                    sGW[(rl_o, lidx)] + tot
                                                )
                            else:
                                for ii in cutlass.range(4):
                                    for hh in cutlass.range_constexpr(2):
                                        if cutlass.const_expr(hh == 0):
                                            xcur = xA
                                            gwp_cur = gwpA
                                            gm_cur = gmA
                                        else:
                                            xcur = xB
                                            gwp_cur = gwpB
                                            gm_cur = gmB
                                        i = 2 * ii + hh
                                        rl = row0 + i
                                        valid = rl < sel_cnt
                                        node = nx_node[hh]
                                        in_side = ii < 3
                                        # endpoint / edge ids of row i+2 (or the next side's first rows): issued before
                                        # this row's math so the shared-memory latency is off the next-load critical path
                                        rl2 = (rl + 2) if in_side else (row0 + hh)
                                        nside2 = side if in_side else (1 - side)
                                        node2 = cute.arch.make_warp_uniform(sEI_t[(nside2, rl2)])
                                        el2 = sE_t[rl2]

                                        for tt in cutlass.range_constexpr(nterms):
                                            for q4 in cutlass.range_constexpr(2 if d == 5 else 1):
                                                if cutlass.const_expr(p < 4):
                                                    cute.autovec_copy(
                                                        sWig03_t[
                                                            (rl, (None, WIG_SLOTS[p][tt] // 4 + q4))
                                                        ],
                                                        wsel[(tt, (None, q4))],
                                                    )
                                                else:
                                                    cute.autovec_copy(
                                                        sWig45_s[
                                                            (
                                                                rl,
                                                                (
                                                                    None,
                                                                    (WIG_SLOTS[p][tt] - 24) // 4
                                                                    + q4,
                                                                ),
                                                            )
                                                        ],
                                                        wsel[(tt, (None, q4))],
                                                    )
                                        cute.autovec_copy(
                                            _wigner_radial_row(sR_row, sR_flat, buf, rl, lane, p),
                                            rf,
                                        )
                                        for b4 in cutlass.range_constexpr(4):
                                            rf[b4] = (
                                                rf[b4] + bias4[b4]
                                            )  # radial = accumulator + bias (identical fp32 add)
                                        same = runst[1] if runst[0] == node else cutlass.Int32(0)
                                        same = same if valid else cutlass.Int32(0)
                                        if same == 0:
                                            if runst[1] == 1:
                                                _deposit(
                                                    gx_r, runst[0], x0, d, lane, dxacc, pol_red
                                                )
                                        _wig_row_dynamic(
                                            rf,
                                            tuple(gm_cur),
                                            tuple(xcur),
                                            wsel,
                                            gwp_cur,
                                            grf,
                                            tuple(dxacc),
                                            tuple(terms),
                                            tuple(order),
                                            d,
                                            same == 1,
                                        )
                                        # Publish this row before unrelated next-row input loads. On the final row,
                                        # all of this warp's grad_radial writes are complete, so dX may proceed
                                        # while Wigner prefetches the next group and finishes its reductions.
                                        if cutlass.const_expr(self.scale_grad_radial):
                                            _publish_grad_amax_pair(
                                                grf,
                                                grad_amax_pair,
                                                grad_amax_pairs,
                                                buf,
                                                4 * w8 + ii,
                                                lane,
                                                hh,
                                            )
                                        cute.autovec_copy(
                                            grf,
                                            _wigner_radial_row(sR_row, sR_flat, buf, rl, lane, p),
                                        )
                                        if cutlass.const_expr(hh == 1):
                                            if ii == 3:
                                                # Keep g11's existing arrival until all
                                                # old-tile edge-ID reads have retired.
                                                if g != GROUPS - 1:
                                                    cute.arch.mbarrier_arrive(hbar + NR + buf)
                                        # ---- loads for row i+2 into the slots this row's math just consumed
                                        if in_side:
                                            if node2 != node:
                                                _x_load(x_r, node2, x0, d, lane, xcur)
                                            _gm_load(gv, terms, el2, side, lane, gm_cur, pol_gm)
                                        else:
                                            if side == 0:
                                                if node2 != node:
                                                    _x_load(x_r, node2, x0, d, lane, xcur)
                                                _gm_load(gv, terms, el2, 1, lane, gm_cur, pol_gm)
                                            else:
                                                if cutlass.const_expr(p < 5):
                                                    # Only p4 -> p5 retains the same feature band.
                                                    if cutlass.const_expr(spec_n["x0"] != x0):
                                                        _x_load(
                                                            x_r,
                                                            node2,
                                                            spec_n["x0"],
                                                            spec_n["d"],
                                                            lane,
                                                            xcur,
                                                        )
                                                    else:
                                                        if node2 != node:
                                                            _x_load(
                                                                x_r,
                                                                node2,
                                                                spec_n["x0"],
                                                                spec_n["d"],
                                                                lane,
                                                                xcur,
                                                            )
                                                    _gm_load(
                                                        gv_n,
                                                        spec_n["terms"],
                                                        el2,
                                                        0,
                                                        lane,
                                                        gm_cur,
                                                        pol_gm,
                                                    )
                                        nx_node[hh] = node2

                                        runst[0] = node
                                        runst[1] = cutlass.Int32(1) if valid else cutlass.Int32(0)

                                    # ---- joint grad_wigner reduction of rows 2ii (gwpA) and 2ii+1 (gwpB): one lane-halving
                                    #      tree over 2*nv values per row pair (both rows' loads are already in flight)
                                    rlA = row0 + 2 * ii
                                    okA = rlA < sel_cnt
                                    okB = (rlA + 1) < sel_cnt
                                    elA = sE_t[rlA]
                                    elB = sE_t[rlA + 1]
                                    cur = []
                                    for tt in cutlass.range_constexpr(nterms):
                                        for jx in cutlass.range_constexpr(d):
                                            cur.append(gwpA[(tt, jx)])  # noqa: PERF401 - Preserve qualified constexpr flattening and register reads.
                                    for tt in cutlass.range_constexpr(nterms):
                                        for jx in cutlass.range_constexpr(d):
                                            cur.append(gwpB[(tt, jx)])  # noqa: PERF401 - Preserve qualified constexpr flattening and register reads.
                                    for rsi in cutlass.range_constexpr(5):
                                        ro, rn, rh = rplan2[rsi]
                                        if cutlass.const_expr(rn == 1):
                                            rv0 = cur[0]
                                            cur = [rv0 + cute.arch.shuffle_sync_bfly(rv0, ro)]
                                        else:
                                            rbit = (lane & ro) != 0
                                            nxt = []
                                            for rk in cutlass.range_constexpr(rh):
                                                rlo = _pad_get(cur, rk, self.f32)
                                                rhi = _pad_get(cur, rh + rk, self.f32)
                                                rsend = rlo if rbit else rhi
                                                rkeep = rhi if rbit else rlo
                                                rrecv = cute.arch.shuffle_sync_bfly(rsend, ro)
                                                nxt.append(rkeep + rrecv)
                                            cur = nxt
                                    tot = cur[0]
                                    is_owner = ((cutlass.Int32(owner_mask2) >> lane) & 1) == 1
                                    # Row and term are the first two butterfly split bits.
                                    isB = (lane & 16) != 0
                                    term = (lane >> 3) & 1
                                    if cutlass.const_expr(d == 3):
                                        jidx = (lane >> 1) & 3
                                    else:
                                        jidx = (lane & 7) - ((lane >> 2) & 1)
                                    lidx = term * d + jidx
                                    rl_o = (rlA + 1) if isB else rlA
                                    el_o = elB if isB else elA
                                    ok_o = okB if isB else okA
                                    gcol = (
                                        ws
                                        + terms[0][2] * d
                                        + jidx
                                        + term * ((terms[1][2] - terms[0][2]) * d)
                                    )
                                    if is_owner:
                                        if ok_o:
                                            if side == 0:
                                                sGW[(rl_o, lidx)] = tot
                                            else:
                                                gw_v[(cutlass.Int64(el_o), gcol)] = (
                                                    sGW[(rl_o, lidx)] + tot
                                                )
                            if runst[1] == 1:
                                _deposit(gx_r, runst[0], x0, d, lane, dxacc, pol_red)
                        # The next pair can assign these sGW slots to different
                        # lanes. Retire all target-side reads before that reuse.
                        cute.arch.sync_warp()
                        if cutlass.const_expr(p == 5):
                            # Exactly one deferred g11 arrival per Wigner thread:
                            # MMA may recycle sE only after this final epilogue.
                            final_buf = (Gw + GROUPS - 1) % NR
                            cute.arch.mbarrier_arrive(hbar + NR + final_buf)
                            cute.arch.mbarrier_arrive(retire_bar)
                    Gw = Gw + GROUPS

        # No CTA may free its SMEM while a peer can still release a weight stage.
        if cutlass.const_expr(CLUSTER_M > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()


# The runtime module owns compilation, device selection, and partition workspaces.
__all__ = [
    "CH",
    "EdgePartition",
    "FusedRadialWigner",
    "GROUPS",
    "MAXK",
    "MAX_PASSES",
    "NODE_BYTES",
    "PART_CHUNK",
    "PASS_BYTES",
    "TILE_M",
]
