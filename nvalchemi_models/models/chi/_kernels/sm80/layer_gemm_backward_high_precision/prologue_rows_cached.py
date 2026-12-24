# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent P3 cached-arithmetic/register-lifetime experiment; GPU-unverified."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

F32 = cutlass.Float32


def _v4(t, row, c):
    return cute.local_tile(t[row, None], (4,), (c,))


def _g4(t, c):
    return cute.local_tile(t, (4,), (c,))


class _P3RowsCachedArithmetic:
    """Baseline two-barrier serial-gather P3 with cached arithmetic intermediates."""

    def __init__(self, has_sc, has_dxr, threads, nchunks, d):
        self.has_sc = has_sc
        self.has_dxr = has_dxr
        self.threads = threads
        self.nchunks = nchunks
        self.d = d
        self.full_chunks = d == 4 * threads * nchunks

    @cute.jit
    def gather(self, red, slot):
        t = red[slot, 0]
        for i in cutlass.range_constexpr(1, self.threads // 32):
            t = t + red[slot, i]
        return t

    @cute.jit
    def __call__(self, dn, xv, ybr, ga, gb, sc, dxr, mask, dt, a, eps: F32, stream: cuda.CUstream):
        self.kernel(
            eps,
            dn.iterator,
            xv.iterator,
            ybr.iterator,
            ga.iterator,
            gb.iterator,
            sc.iterator,
            dxr.iterator,
            mask.iterator,
            dt.iterator,
            a.iterator,
        ).launch(grid=[dn.shape[0], 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        eps: F32,
        p_dn: cute.Pointer,
        p_xv: cute.Pointer,
        p_ybr: cute.Pointer,
        p_ga: cute.Pointer,
        p_gb: cute.Pointer,
        p_sc: cute.Pointer,
        p_dxr: cute.Pointer,
        p_mask: cute.Pointer,
        p_dt: cute.Pointer,
        p_a: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        rl = cute.make_layout((row + 1, self.d), stride=(self.d, 1))
        gl = cute.make_layout((self.d,))
        dn = cute.make_tensor(p_dn, rl)
        xv = cute.make_tensor(p_xv, rl)
        ybr = cute.make_tensor(p_ybr, rl)
        dxr = cute.make_tensor(p_dxr, rl)
        dt = cute.make_tensor(p_dt, rl)
        a = cute.make_tensor(p_a, rl)
        ga = cute.make_tensor(p_ga, gl)
        gb = cute.make_tensor(p_gb, gl)
        sc = cute.make_tensor(p_sc, cute.make_layout((1,)))
        mask = cute.make_tensor(p_mask, cute.make_layout((row + 1,)))
        d = dn.shape[1]
        nch = d // 4
        nc = self.nchunks
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), F32, num_bits_per_copy=128)
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(
            F32, cute.make_layout((4, self.threads // 32), stride=(self.threads // 32, 1)), 16
        )
        flag = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 16)
        if tidx == 0:
            flag[0] = mask[row]
        s = F32(1.0)
        if cutlass.const_expr(self.has_sc):
            s = sc[0]
        fx = cute.make_rmem_tensor((4, nc), F32)
        fd = cute.make_rmem_tensor((4, nc), F32)
        gain_b = cute.make_rmem_tensor((4,), F32)
        fy = cute.make_rmem_tensor((4, nc), F32)
        fa = cute.make_rmem_tensor((4, nc), F32)
        fr = cute.make_rmem_tensor((4, nc), F32)
        for j in cutlass.range_constexpr(nc):
            c = j * self.threads + tidx
            valid = True
            if cutlass.const_expr(not self.full_chunks):
                valid = c < nch
            if valid:
                cute.copy(atom, _v4(xv, row, c), fx[None, j])
                cute.copy(atom, _v4(dn, row, c), fd[None, j])
                cute.copy(atom, _g4(gb, c), gain_b)
                fd[None, j].store(gain_b.load() * fd[None, j].load())
                cute.copy(atom, _v4(ybr, row, c), fy[None, j])
                cute.copy(atom, _g4(ga, c), fa[None, j])
                if cutlass.const_expr(self.has_dxr):
                    cute.copy(atom, _v4(dxr, row, c), fr[None, j])
        sxx = F32(0.0)
        sxgd = F32(0.0)
        syy = F32(0.0)
        for j in cutlass.range_constexpr(nc):
            c = j * self.threads + tidx
            valid = True
            if cutlass.const_expr(not self.full_chunks):
                valid = c < nch
            if valid:
                x = fx[None, j].load()
                y = fy[None, j].load()
                sxx = sxx + (x * x).reduce(cute.ReductionOp.ADD, F32(0.0), 0)
                sxgd = sxgd + (x * fd[None, j].load()).reduce(cute.ReductionOp.ADD, F32(0.0), 0)
                syy = syy + (y * y).reduce(cute.ReductionOp.ADD, F32(0.0), 0)
        sxx = cute.arch.warp_reduction_sum(sxx)
        sxgd = cute.arch.warp_reduction_sum(sxgd)
        syy = cute.arch.warp_reduction_sum(syy)
        if lane == 0:
            red[0, warp] = sxx
            red[1, warp] = sxgd
            red[2, warp] = syy
        cute.arch.sync_threads()
        sxx = self.gather(red, 0)
        sxgd = self.gather(red, 1)
        syy = self.gather(red, 2)
        inv_d = F32(1.0 / self.d)
        r1 = cute.rsqrt(sxx * inv_d + eps)
        c1 = r1 * (sxgd * inv_d)
        rc1 = r1 * c1
        r2 = cute.rsqrt(syy * inv_d + eps)
        sygt = F32(0.0)
        for j in cutlass.range_constexpr(nc):
            c = j * self.threads + tidx
            valid = True
            if cutlass.const_expr(not self.full_chunks):
                valid = c < nch
            if valid:
                for i in cutlass.range_constexpr(4):
                    t = r1 * cute.fma(-fx[i, j], rc1, fd[i, j])
                    if cutlass.const_expr(self.has_dxr):
                        t = t + fr[i, j]
                    if cutlass.const_expr(self.has_sc):
                        t = t * s
                    fd[i, j] = t
                if flag[0] != 0:
                    cute.copy(atom, fd[None, j], _v4(dt, row, c))
                else:
                    fr[None, j].fill(0.0)
                    cute.copy(atom, fr[None, j], _v4(dt, row, c))
                fx[None, j].store(fa[None, j].load() * fd[None, j].load())
                sygt = sygt + (fy[None, j].load() * fx[None, j].load()).reduce(
                    cute.ReductionOp.ADD, F32(0.0), 0
                )
        sygt = cute.arch.warp_reduction_sum(sygt)
        if lane == 0:
            red[3, warp] = sygt
        cute.arch.sync_threads()
        c2 = r2 * (self.gather(red, 3) * inv_d)
        rc2 = r2 * c2
        if flag[0] != 0:
            for j in cutlass.range_constexpr(nc):
                c = j * self.threads + tidx
                valid = True
                if cutlass.const_expr(not self.full_chunks):
                    valid = c < nch
                if valid:
                    for i in cutlass.range_constexpr(4):
                        fx[i, j] = r2 * cute.fma(-fy[i, j], rc2, fx[i, j])
                    cute.copy(atom, fx[None, j], _v4(a, row, c))
        else:
            fd.fill(0.0)
            for j in cutlass.range_constexpr(nc):
                c = j * self.threads + tidx
                valid = True
                if cutlass.const_expr(not self.full_chunks):
                    valid = c < nch
                if valid:
                    cute.copy(atom, fd[None, j], _v4(a, row, c))
