# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Block-diagonal (per-irrep) linear layer in one launch: fp32 SIMT tiled GEMM.

For every irrep block b: out_b[(n,m), :] = in_b[(n,m), :] @ W_b  (+ bias[modal[n]] on 0e blocks).
Buffers are flat block-major (engine/layout.py); block b of a buffer with N rows is the
contiguous matrix [N*d_b, K_b] starting at N*cum_b. A work table lists (block, row tile,
column tile) so one launch covers all blocks; it depends only on N and is rebuilt on the host.

Tiles: BM×BN = 64×64 outputs per CTA, BK = 16, 256 threads × (4×4) outputs. For few rows (small
systems) ``make_linear_split`` covers SBM×BN = 16×64 outputs per CTA and splits the K reduction among
four groups of 64 threads, summed in a fixed order (deterministic): four times the CTAs, each with a
quarter of the reduction.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import numpy as np
import torch
from cutlass.experimental import primitives as prims

BM, BN, BK = 64, 64, 16
NT = 256
SBM, G = 16, 4  # make_linear_split: rows per CTA and K groups (G * 64 threads)


class LinPlan:
    """Static description of one block-diagonal linear: blocks [(in_cum, d, Kin, out_cum, Kout,
    w_off, bias_off or -1)] and the packed weight buffer."""

    def __init__(self, blocks, W):
        self.blocks = blocks
        self.W = W

    def tiles(self, N, device, bm=BM):
        """Work table (block, row, column tile) of N node rows with bm-row tiles (BM or SBM)."""
        key = (N, str(device), bm)
        if not hasattr(self, "_tiles"):
            self._tiles = {}
        if key not in self._tiles:
            parts = []
            for bi, (_, d, _, _, Kout, _, _) in enumerate(self.blocks):
                rt = (N * d + bm - 1) // bm
                ct = (Kout + BN - 1) // BN
                i = torch.arange(rt * ct)
                parts.append(
                    torch.stack([torch.full_like(i, bi), (i // ct) * bm, (i % ct) * BN], 1)
                )
            self._tiles[key] = torch.cat(parts).to(torch.int32).to(device).contiguous()
        return self._tiles[key]


def make_plan(in_blocks, out_blocks, weights, transpose=False, bias=None):
    """weights: {ir: W [Kin, Kout]} (transpose=True uses Wᵀ); bias: {ir: [M, Kout]} or None."""
    ib = {b.ir: b for b in in_blocks}
    blocks, ws, off = [], [], 0
    boff = 0
    bs = []
    for b in out_blocks:
        if b.ir not in weights or b.ir not in ib:
            continue
        W = weights[b.ir].T if transpose else weights[b.ir]
        W = W.contiguous().float()
        a = ib[b.ir]
        if W.shape != (a.K, b.K):
            raise ValueError(f"linear block {b.ir}: weight shape {tuple(W.shape)} != {(a.K, b.K)}")
        bo = -1
        if bias is not None and b.ir in bias:
            bo = boff
            bs.append(bias[b.ir].float().contiguous().view(-1))
            boff += bias[b.ir].numel()
        blocks.append((a.cum, a.d, a.K, b.cum, b.K, off, bo))
        ws.append(W.view(-1))
        off += W.numel()
    Wbuf = torch.cat(ws).contiguous()
    Bbuf = (
        torch.cat(bs).contiguous() if bs else torch.zeros(1, device=Wbuf.device, dtype=Wbuf.dtype)
    )
    return LinPlan(blocks, Wbuf), Bbuf


class SpeciesPlan:
    """Self-connection: out_b[(n, m), :] += in_b[(n, m), :] @ W_b[z(n)] for every irrep block b present in both
    buffers, with one weight matrix per species. Node rows are padded so every TILE-atom tile holds one
    species (engine._sc_tiles); the work table lists (block, row, column tile, row end, species) per tile."""

    TILE = 32

    def __init__(self, blocks, W, zsize):
        self.blocks = (
            blocks  # (in_cum, d, Kin, out_cum, Kout, w_off, -1); w_off: species 0's matrix
        )
        self.W = W
        self.zsize = zsize  # floats between two species' matrices of a block (per block)

    def template(self, bm=BM):
        """Work items of atom tile 0 with bm-row tiles, [K, 5] int32 (host): (block, row, column tile,
        row end, rows per atom tile). Atom tile j has the same items with rows shifted by j times the last
        column and its species as the fifth entry (``tiles``); items are independent (each adds one output
        tile)."""
        if not hasattr(self, "_template"):
            self._template = {}
        if bm not in self._template:
            items = []
            for bi, (_, d, _, _, Kout, _, _) in enumerate(self.blocks):
                span = self.TILE * d
                items.extend(
                    (bi, r0, c0, min(r0 + bm, span), span)
                    for r0 in range(0, span, bm)
                    for c0 in range(0, Kout, BN)
                )
            self._template[bm] = np.asarray(items, dtype=np.int32).reshape(-1, 5)
        return self._template[bm]

    def tiles(self, tz, bm=BM):
        """Work table (block, row, column tile, row end, species) of every item, [items, 5] int32 on the
        host, for ``tz``: the species of every TILE-atom tile (host sequence)."""
        tm = self.template(bm)
        tz = np.asarray(tz, dtype=np.int32)
        shift = np.arange(tz.shape[0], dtype=np.int32)[:, None] * tm[None, :, 4]
        work = np.empty((tz.shape[0], tm.shape[0], 5), dtype=np.int32)
        work[:, :, 0] = tm[:, 0]
        work[:, :, 1] = tm[:, 1] + shift
        work[:, :, 2] = tm[:, 2]
        work[:, :, 3] = tm[:, 3] + shift
        work[:, :, 4] = tz[:, None]
        return work.reshape(-1, 5)


def make_species_plan(in_blocks, out_blocks, weights, transpose=False):
    """weights: {ir: W [Z, Kin, Kout]} (transpose=True uses W[z]ᵀ)."""
    ib = {b.ir: b for b in in_blocks}
    blocks, ws, off = [], [], 0
    zsize = []
    for b in out_blocks:
        if b.ir not in weights or b.ir not in ib:
            continue
        W = weights[b.ir].transpose(1, 2) if transpose else weights[b.ir]
        W = W.contiguous().float()
        a = ib[b.ir]
        if W.shape[1:] != (a.K, b.K):
            raise ValueError(
                f"self-connection {b.ir}: weight shape {tuple(W.shape)} != (Z, {a.K}, {b.K})"
            )
        blocks.append((a.cum, a.d, a.K, b.cum, b.K, off, -1))
        zsize.append(a.K * b.K)
        ws.append(W.view(-1))
        off += W.numel()
    return SpeciesPlan(blocks, torch.cat(ws).contiguous(), zsize)


SA = BK + 4  # row stride (floats) of the A tile in smem: [BM rows][BK] + pad
SB = BN + 4  # row stride of the B tile: [BK rows][BN] + pad


def make_linear(plan, species=False):
    """Block-diagonal linear over node rows, with node ranges: rows [in0, in0+Nr) of an Nin-node input buffer map to rows
    [out0, out0+Nr) of an Nout-node output buffer (Nr = Nin = Nout, in0 = out0 = 0 for a whole layer).
    16-byte cp.async tiles in a double-buffered smem
    pipeline (row-major A tile, so the inner loop reads are broadcast / conflict-light).
    Needs Kin % BK == 0, Kout % 4 == 0 and 16-byte aligned block offsets (true for SevenNet).
    species=True (a SpeciesPlan): each work item also carries its row end and its species, whose weight
    matrix it uses, and the products are added to ``out`` (the self-connection)."""
    blocks = plan.blocks
    SPECIES = bool(species)
    zsize = plan.zsize if SPECIES else [0] * len(blocks)
    for _, _, Kin, _, Kout, _, _ in blocks:
        if Kin % BK or Kout % 4:
            raise ValueError(f"linear block widths {Kin} -> {Kout} are not supported")

    @cute.kernel
    def kernel(
        work: cute.Tensor,
        x: cute.Tensor,
        W: cute.Tensor,
        B: cute.Tensor,
        modal: cute.Tensor,
        out: cute.Tensor,
        Nr: cutlass.Int32,
        Nin: cutlass.Int32,
        Nout: cutlass.Int32,
        in0: cutlass.Int32,
        out0: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        wi, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        sA = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((2, BM, SA), stride=(BM * SA, SA, 1)), 16
        )
        sB = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((2, BK, SB), stride=(BK * SB, SB, 1)), 16
        )
        bsel = work[wi, 0]
        r0 = work[wi, 1]
        c0 = work[wi, 2]
        tr = tid // 16  # 16 × 16 thread grid, 4 × 4 outputs each
        tc = tid % 16
        # copy roles: one 16-byte chunk of A (row ar, quarter aq) and of B (row bk, chunk bq) per thread
        ar = tid // 4
        aq = tid % 4
        bk = tid // 16
        bq = tid % 16
        for bi, (in_cum, d, Kin, out_cum, Kout, w_off, b_off) in enumerate(blocks):
            if bsel == bi:
                R = Nr * d  # rows of this call (a node range)
                wo = w_off
                if cutlass.const_expr(SPECIES):
                    R = work[wi, 3]  # the end of this tile's species rows
                    wo = w_off + work[wi, 4] * zsize[bi]
                xb = Nin * in_cum + in0 * (d * Kin)  # buffers may hold more nodes than Nr
                ob = Nout * out_cum + out0 * (d * Kout)
                arow = r0 + ar
                asz = cutlass.Int32(16)
                if arow >= R:
                    arow = r0
                    asz = cutlass.Int32(0)
                bcol = c0 + bq * 4
                bsz = cutlass.Int32(16)
                if bcol >= Kout:
                    bcol = c0
                    bsz = cutlass.Int32(0)
                a_src = xb + arow * Kin + aq * 4
                b_src = wo + bk * Kout + bcol
                acc = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)
                for q in cutlass.range_constexpr(16):
                    acc[q] = cutlass.Float32(0.0)
                nk = Kin // BK
                prims.cp_async_shared_global(
                    sA.iterator + (ar * SA + aq * 4), x.iterator + a_src, 16, "cg", cp_size=asz
                )
                prims.cp_async_shared_global(
                    sB.iterator + (bk * SB + bq * 4), W.iterator + b_src, 16, "cg", cp_size=bsz
                )
                cute.arch.cp_async_commit_group()
                for kt in cutlass.range(nk):
                    buf = kt % 2
                    if kt + 1 < nk:
                        k1 = (kt + 1) * BK
                        nb = 1 - buf
                        prims.cp_async_shared_global(
                            sA.iterator + (nb * BM * SA + ar * SA + aq * 4),
                            x.iterator + (a_src + k1),
                            16,
                            "cg",
                            cp_size=asz,
                        )
                        prims.cp_async_shared_global(
                            sB.iterator + (nb * BK * SB + bk * SB + bq * 4),
                            W.iterator + (b_src + k1 * Kout),
                            16,
                            "cg",
                            cp_size=bsz,
                        )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    for k in cutlass.range_constexpr(BK):
                        a = [sA[buf, tr * 4 + i, k] for i in range(4)]
                        b = [sB[buf, k, tc * 4 + j] for j in range(4)]
                        for i in cutlass.range_constexpr(4):
                            for j in cutlass.range_constexpr(4):
                                acc[i * 4 + j] = acc[i * 4 + j] + a[i] * b[j]
                    cute.arch.sync_threads()
                for i in cutlass.range_constexpr(4):
                    r = r0 + tr * 4 + i
                    if r < R:
                        for j in cutlass.range_constexpr(4):
                            c = c0 + tc * 4 + j
                            if c < Kout:
                                v = acc[i * 4 + j]
                                if cutlass.const_expr(b_off >= 0):
                                    v = v + B[b_off + modal[out0 + r // d] * Kout + c]
                                if cutlass.const_expr(SPECIES):
                                    v = v + out[ob + r * Kout + c]
                                out[ob + r * Kout + c] = v

    @cute.jit
    def launch(
        work: cute.Tensor,
        x: cute.Tensor,
        W: cute.Tensor,
        B: cute.Tensor,
        modal: cute.Tensor,
        out: cute.Tensor,
        Nr: cutlass.Int32,
        Nin: cutlass.Int32,
        Nout: cutlass.Int32,
        in0: cutlass.Int32,
        out0: cutlass.Int32,
        n_work: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(work, x, W, B, modal, out, Nr, Nin, Nout, in0, out0).launch(
            stream=stream, grid=[n_work, 1, 1], block=[NT, 1, 1]
        )

    return launch


def make_linear_split(plan, species=False):
    """``make_linear`` for few rows: SBM×BN outputs per CTA, the K reduction split among G groups of 64
    threads (group g takes the K tiles g, g + G, ...) and the G partial tiles summed in a fixed order.
    Same arguments; the work table has SBM-row tiles (``LinPlan.tiles(N, device, SBM)``,
    ``SpeciesPlan.template(SBM)``)."""
    blocks = plan.blocks
    SPECIES = bool(species)
    zsize = plan.zsize if SPECIES else [0] * len(blocks)
    for _, _, Kin, _, Kout, _, _ in blocks:
        if Kin % BK or Kout % 4:
            raise ValueError(f"linear block widths {Kin} -> {Kout} are not supported")
    A_STAGE = SBM * SA  # floats of one group's A tile
    B_STAGE = BK * SB  # floats of one group's B tile

    @cute.kernel
    def kernel(
        work: cute.Tensor,
        x: cute.Tensor,
        W: cute.Tensor,
        B: cute.Tensor,
        modal: cute.Tensor,
        out: cute.Tensor,
        Nr: cutlass.Int32,
        Nin: cutlass.Int32,
        Nout: cutlass.Int32,
        in0: cutlass.Int32,
        out0: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        wi, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.Float32, cute.make_layout(2 * G * A_STAGE), 16)
        # B stages; after the reduction loop also the G partial tiles [G][SBM][SB]
        sB = smem.allocate_tensor(cutlass.Float32, cute.make_layout(2 * G * B_STAGE), 16)
        bsel = work[wi, 0]
        r0 = work[wi, 1]
        c0 = work[wi, 2]
        g = tid // 64  # K group
        t = tid % 64
        tr = t // 16  # 4 × 16 threads, 4 × 4 outputs each
        tc = t % 16
        ar = t // 4  # copy roles: one 16-byte chunk of A, four of B (rows bk, bk + 4, ...)
        aq = t % 4
        bk = t // 16
        bq = t % 16
        for bi, (in_cum, d, Kin, out_cum, Kout, w_off, b_off) in enumerate(blocks):
            if bsel == bi:
                R = Nr * d
                wo = w_off
                if cutlass.const_expr(SPECIES):
                    R = work[wi, 3]
                    wo = w_off + work[wi, 4] * zsize[bi]
                xb = Nin * in_cum + in0 * (d * Kin)
                ob = Nout * out_cum + out0 * (d * Kout)
                arow = r0 + ar
                asz = cutlass.Int32(16)
                if arow >= R:
                    arow = r0
                    asz = cutlass.Int32(0)
                bcol = c0 + bq * 4
                bsz = cutlass.Int32(16)
                if bcol >= Kout:
                    bcol = c0
                    bsz = cutlass.Int32(0)
                a_src = xb + arow * Kin + aq * 4
                b_src = wo + bk * Kout + bcol
                acc = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)
                for q in cutlass.range_constexpr(16):
                    acc[q] = cutlass.Float32(0.0)
                nk = Kin // BK
                nit = (nk + G - 1) // G
                # stage 0: K tile g
                k0 = g * BK
                sa = asz
                sb = bsz
                if g >= nk:
                    k0 = 0
                    sa = cutlass.Int32(0)
                    sb = cutlass.Int32(0)
                prims.cp_async_shared_global(
                    sA.iterator + (g * A_STAGE + ar * SA + aq * 4),
                    x.iterator + (a_src + k0),
                    16,
                    "cg",
                    cp_size=sa,
                )
                for i in cutlass.range_constexpr(4):
                    prims.cp_async_shared_global(
                        sB.iterator + (g * B_STAGE + (bk + 4 * i) * SB + bq * 4),
                        W.iterator + (b_src + (k0 + 4 * i) * Kout),
                        16,
                        "cg",
                        cp_size=sb,
                    )
                cute.arch.cp_async_commit_group()
                for it in cutlass.range(nit):
                    buf = it % 2
                    if it + 1 < nit:
                        kt = (it + 1) * G + g
                        k1 = kt * BK
                        sa = asz
                        sb = bsz
                        if kt >= nk:
                            k1 = 0
                            sa = cutlass.Int32(0)
                            sb = cutlass.Int32(0)
                        nb = (1 - buf) * G + g
                        prims.cp_async_shared_global(
                            sA.iterator + (nb * A_STAGE + ar * SA + aq * 4),
                            x.iterator + (a_src + k1),
                            16,
                            "cg",
                            cp_size=sa,
                        )
                        for i in cutlass.range_constexpr(4):
                            prims.cp_async_shared_global(
                                sB.iterator + (nb * B_STAGE + (bk + 4 * i) * SB + bq * 4),
                                W.iterator + (b_src + (k1 + 4 * i) * Kout),
                                16,
                                "cg",
                                cp_size=sb,
                            )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    ab = (buf * G + g) * A_STAGE + tr * 4 * SA
                    bb = (buf * G + g) * B_STAGE + tc * 4
                    for k in cutlass.range_constexpr(BK):
                        a = [sA[ab + i * SA + k] for i in range(4)]
                        b = [sB[bb + k * SB + j] for j in range(4)]
                        for i in cutlass.range_constexpr(4):
                            for j in cutlass.range_constexpr(4):
                                acc[i * 4 + j] = acc[i * 4 + j] + a[i] * b[j]
                    cute.arch.sync_threads()
                # the G partial tiles, summed in group order
                for i in cutlass.range_constexpr(4):
                    for j in cutlass.range_constexpr(4):
                        sB[(g * SBM + tr * 4 + i) * SB + tc * 4 + j] = acc[i * 4 + j]
                cute.arch.sync_threads()
                rr = tid // 16
                cc = (tid % 16) * 4
                r = r0 + rr
                if r < R:
                    for j in cutlass.range_constexpr(4):
                        c = c0 + cc + j
                        if c < Kout:
                            v = sB[rr * SB + cc + j]
                            for q in cutlass.range_constexpr(1, G):
                                v = v + sB[(q * SBM + rr) * SB + cc + j]
                            if cutlass.const_expr(b_off >= 0):
                                v = v + B[b_off + modal[out0 + r // d] * Kout + c]
                            if cutlass.const_expr(SPECIES):
                                v = v + out[ob + r * Kout + c]
                            out[ob + r * Kout + c] = v

    @cute.jit
    def launch(
        work: cute.Tensor,
        x: cute.Tensor,
        W: cute.Tensor,
        B: cute.Tensor,
        modal: cute.Tensor,
        out: cute.Tensor,
        Nr: cutlass.Int32,
        Nin: cutlass.Int32,
        Nout: cutlass.Int32,
        in0: cutlass.Int32,
        out0: cutlass.Int32,
        n_work: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kernel(work, x, W, B, modal, out, Nr, Nin, Nout, in0, out0).launch(
            stream=stream, grid=[n_work, 1, 1], block=[G * 64, 1, 1]
        )

    return launch
