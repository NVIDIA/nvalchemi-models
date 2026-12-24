# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.runtime import make_fake_stream
from register_a_tile import RegAWgrad
from split_k_reduce import ReduceWgrad
from tall_192_tile import TailReduce, Tall192Wgrad


class Wgrad:
    def __init__(self, bn=128):
        self.bm = 64
        self.bn = bn
        self.bk = 64

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        dy: cute.Tensor,
        mask: cute.Tensor,
        out: cute.Tensor,
        variant: cutlass.Int32,
        m: cutlass.Int32,
        n: cutlass.Int32,
        r: cutlass.Int32,
        xld: cutlass.Int32,
        xoff: cutlass.Int32,
        dld: cutlass.Int32,
        doff: cutlass.Int32,
        stream,
    ):
        mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                cutlass.BFloat16,
                cutlass.Float32,
                (64, self.bn, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.MN,
                OperandMajorMode.MN,
            )
        )
        atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.MN_SW128, cutlass.BFloat16
        )
        la = cute.tile_to_shape(atom, (self.bm, self.bk), order=(0, 1))
        lb = cute.tile_to_shape(atom, (self.bn, self.bk), order=(0, 1))
        self.kernel(x, dy, mask, out, variant, m, n, r, xld, xoff, dld, doff, mma, la, lb).launch(
            grid=(cute.ceil_div(m, self.bm), cute.ceil_div(n, self.bn), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        dy: cute.Tensor,
        mask: cute.Tensor,
        out: cute.Tensor,
        variant: cutlass.Int32,
        m: cutlass.Int32,
        n: cutlass.Int32,
        r: cutlass.Int32,
        xld: cutlass.Int32,
        xoff: cutlass.Int32,
        dld: cutlass.Int32,
        doff: cutlass.Int32,
        mma: cute.TiledMma,
        la: cute.ComposedLayout,
        lb: cute.ComposedLayout,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bi, bj, _ = cute.arch.block_idx()
        smem = utils.SmemAllocator()
        ah = smem.allocate_tensor(cutlass.BFloat16, la.outer, 128, la.inner)
        al = smem.allocate_tensor(cutlass.BFloat16, la.outer, 128, la.inner)
        bh = smem.allocate_tensor(cutlass.BFloat16, lb.outer, 128, lb.inner)
        bl = smem.allocate_tensor(cutlass.BFloat16, lb.outer, 128, lb.inner)
        smma = mma.get_slice(0)
        fah = mma.make_fragment_A(smma.partition_A(ah))
        fal = mma.make_fragment_A(smma.partition_A(al))
        fbh = mma.make_fragment_B(smma.partition_B(bh))
        fbl = mma.make_fragment_B(smma.partition_B(bl))
        coords = mma.get_slice(tid).partition_C(cute.make_identity_tensor((self.bm, self.bn)))
        total = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        hh = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        cross = cute.make_rmem_tensor(coords.shape, cutlass.Float32)
        total.fill(0)
        for kt in cutlass.range(cute.ceil_div(r, self.bk), unroll=1):
            for z in cutlass.range_constexpr(self.bm * self.bk // 128):
                p = tid + z * 128
                mi = p % self.bm
                ki = p // self.bm
                row = kt * self.bk + ki
                val = cutlass.Float32(0)
                live = row < r
                if row < r:
                    if variant == 3:
                        live = mask[row] != 0
                if live and bi * self.bm + mi < m:
                    val = dy[doff + row * dld + bi * self.bm + mi]
                hi = val.to(cutlass.BFloat16)
                lo = (val - hi.to(cutlass.Float32)).to(cutlass.BFloat16)
                ah[mi, ki] = hi
                al[mi, ki] = lo
            for z in cutlass.range_constexpr(self.bn * self.bk // 128):
                p = tid + z * 128
                ni = p % self.bn
                ki = p // self.bn
                row = kt * self.bk + ki
                val = cutlass.Float32(0)
                live = row < r
                if row < r:
                    if variant == 3:
                        live = mask[row] != 0
                if live and bj * self.bn + ni < n:
                    val = x[xoff + row * xld + bj * self.bn + ni]
                hi = val.to(cutlass.BFloat16)
                lo = (val - hi.to(cutlass.Float32)).to(cutlass.BFloat16)
                bh[ni, ki] = hi
                bl[ni, ki] = lo
            cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()
            hh.fill(0)
            cross.fill(0)
            mma.set(warpgroup.Field.ACCUMULATE, True)
            warpgroup.fence()
            for kk in cutlass.range_constexpr(self.bk // 16):
                cute.gemm(mma, hh, fah[None, None, kk], fbh[None, None, kk], hh)
                cute.gemm(mma, cross, fah[None, None, kk], fbl[None, None, kk], cross)
                cute.gemm(mma, cross, fal[None, None, kk], fbh[None, None, kk], cross)
            warpgroup.commit_group()
            warpgroup.wait_group(0)
            total.store(total.load() + (hh.load() + cross.load()))
            cute.arch.sync_threads()
        for z in cutlass.range_constexpr(cute.size(total)):
            ci, cj = coords[z]
            oi = bi * self.bm + ci
            oj = bj * self.bn + cj
            if oi < m and oj < n:
                out[oi, oj] = total[z]


_compiled = {}


def run(x, dy, row_mask, variant, m, n, r, x_ld, x_off, dy_ld, dy_off, dw):
    if variant not in (3, 4) or not (1 <= r <= 32768):
        raise ValueError("unsupported variant or reduction size")
    valid = (n % 128 == 0 and 256 <= n <= 32768 and m % 4 == 0 and 4 <= m <= 524288) or (
        m % 128 == 0 and 256 <= m <= 32768 and n % 4 == 0 and 4 <= n <= 524288
    )
    if not valid or x_ld < n or dy_ld < m or x_ld % 4 or dy_ld % 4:
        raise ValueError("unsupported matrix view")
    if not (0 <= x_off <= 32768 and 0 <= dy_off <= 32768):
        raise ValueError("unsupported offset")
    max_index = 2147483647
    if max(r * m, r * n, m * n, x_off + r * x_ld, dy_off + r * dy_ld) > max_index:
        raise ValueError("matrix view exceeds int32 scope")
    if x.numel() < x_off + (r - 1) * x_ld + n or dy.numel() < dy_off + (r - 1) * dy_ld + m:
        raise ValueError("matrix view exceeds input buffer")
    # Only compiled code is cached. Inputs and results are always fresh.
    use_tma = (
        variant == 4
        and r >= 128
        and m % 128 == 0
        and n % 128 == 0
        and x_off % 4 == 0
        and dy_off % 4 == 0
    )
    if use_tma:
        props = torch.cuda.get_device_properties(x.device)
        use_tma = props.shared_memory_per_block_optin >= 4 * (64 + 128) * 64 * 4 + 1024
    if use_tma:
        sms = props.multi_processor_count
        limit = min(16, max(1, r // 1024))
        # 192-row tiles (three math warp groups, fewer smem bytes per MAC) when the grid is
        # large enough to skip split-K and they need no more wave time than 128-row tiles.
        # The last partial wave of 192-row tiles is K-split floor(SMs / tail) ways.  The
        # 192-row side may be dW's M (dY^T in registers) or, transposed, dW's N.
        t128 = ((m + 127) // 128) * ((n + 127) // 128)
        splits128 = (
            min(
                range(1, limit + 1),
                key=lambda s: ((t128 * s + sms - 1) // sms) / s + 0.01 * (s - 1),
            )
            if t128 < 2 * sms
            else 1
        )
        cost128 = ((t128 * splits128 + sms - 1) // sms) * 128 / splits128 + 0.01 * (splits128 - 1)

        def plan(rows, cols):
            t = ((rows + 191) // 192) * ((cols + 127) // 128)
            full = (t // sms) * sms
            tail = t - full
            split = (
                min(
                    range(1, min(limit, (r + 127) // 128) + 1),
                    key=lambda s: ((tail * s + sms - 1) // sms) * 192 / s + 2.0 * (s - 1),
                )
                if tail
                else 1
            )
            cost = (
                (t // sms) * 192
                + (((tail * split + sms - 1) // sms) * 192 / split if tail else 0)
                + 0.01 * (split - 1)
            )
            return cost, full, split, t

        smem_ok = (
            props.shared_memory_per_block_optin
            >= 2 * (192 + 128) * 64 * 4 + 2 * 128 * 64 * 4 + 1024
        )
        choice = None
        if smem_ok:
            for trans, (cost, full192, tsplit, tile_count) in (
                (False, plan(m, n)),
                (True, plan(n, m)),
            ):
                # ties go to 192 rows only when no tail split (and its reduce launch) is needed
                if cost < cost128 or (cost == cost128 and tsplit == 1):
                    if (
                        choice is None
                        or cost < choice[1]
                        or (cost == choice[1] and tile_count < choice[4])
                    ):
                        choice = (trans, cost, full192, tsplit, tile_count)
        if choice is not None:
            trans, _, full192, tsplit, _ = choice
            tail192 = (((n if trans else m) + 191) // 192) * (
                ((m if trans else n) + 127) // 128
            ) - full192
            ws = torch.empty(
                (max(1, tail192 * tsplit) * 192 * 128,), dtype=torch.float32, device=x.device
            )
            key = (
                "tall",
                trans,
                full192,
                tsplit,
                m,
                n,
                r,
                x_ld,
                x_off,
                dy_ld,
                dy_off,
                tuple(x.shape),
                tuple(dy.shape),
            )
            fn = _compiled.get(key)
            if fn is None:
                if trans:
                    kern = Tall192Wgrad(
                        n,
                        m,
                        r,
                        dy_ld,
                        dy_off,
                        x_ld,
                        x_off,
                        full_tiles=full192,
                        tail_split=tsplit,
                        trans=True,
                    )
                    args = [
                        from_dlpack(t, assumed_align=16, enable_tvm_ffi=True)
                        for t in (dy, x, dw, ws)
                    ]
                else:
                    kern = Tall192Wgrad(
                        m, n, r, x_ld, x_off, dy_ld, dy_off, full_tiles=full192, tail_split=tsplit
                    )
                    args = [
                        from_dlpack(t, assumed_align=16, enable_tvm_ffi=True)
                        for t in (x, dy, dw, ws)
                    ]
                fn = cute.compile(
                    kern,
                    *args,
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    options="--enable-tvm-ffi",
                )
                _compiled[key] = fn
            if trans:
                fn(dy, x, dw, ws)
            else:
                fn(x, dy, dw, ws)
            if tsplit > 1:
                rkey = ("tailred", trans, full192, tsplit, m, n)
                red = _compiled.get(rkey)
                if red is None:
                    rargs = [
                        from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in (ws, dw)
                    ]
                    red = cute.compile(
                        TailReduce(n, m, full192, tsplit, trans=True)
                        if trans
                        else TailReduce(m, n, full192, tsplit),
                        *rargs,
                        make_fake_stream(use_tvm_ffi_env_stream=True),
                        options="--enable-tvm-ffi",
                    )
                    _compiled[rkey] = red
                red(ws, dw)
            return
        splits = splits128
        work = (
            dw
            if splits == 1
            else torch.empty((splits * m, n), dtype=torch.float32, device=x.device)
        )
        key = ("tma", splits, m, n, r, x_ld, x_off, dy_ld, dy_off, tuple(x.shape), tuple(dy.shape))
        fn = _compiled.get(key)
        if fn is None:
            args = [from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in (x, dy, work)]
            fn = cute.compile(
                RegAWgrad(
                    m,
                    n,
                    r,
                    x_ld,
                    x_off,
                    dy_ld,
                    dy_off,
                    raw_stages=2,
                    split_stages=2,
                    bm=128,
                    convert_wgs=2,
                    packed_high=True,
                    splits=splits,
                ),
                *args,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled[key] = fn
        fn(x, dy, work)
        if splits > 1:
            rkey = ("reduce", m, n, splits)
            red = _compiled.get(rkey)
            if red is None:
                rargs = [from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in (work, dw)]
                red = cute.compile(
                    ReduceWgrad(m, n, splits),
                    *rargs,
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    options="--enable-tvm-ffi",
                )
                _compiled[rkey] = red
            red(work, dw)
        return
    key = ("generic", tuple(x.shape), tuple(dy.shape), tuple(row_mask.shape), tuple(dw.shape))
    fn = _compiled.get(key)
    if fn is None:
        args = [
            from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in (x, dy, row_mask, dw)
        ]
        fn = cute.compile(
            Wgrad(),
            *args,
            variant,
            m,
            n,
            r,
            x_ld,
            x_off,
            dy_ld,
            dy_off,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _compiled[key] = fn
    fn(x, dy, row_mask, dw, variant, m, n, r, x_ld, x_off, dy_ld, dy_off)
