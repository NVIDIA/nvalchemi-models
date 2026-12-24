# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
import torch  # noqa: F401
from cutlass import Float32, Int32, Int64, const_expr  # noqa: F401

_GMEM = cute.AddressSpace.gmem
_VEC = 4
_WARPS = 4
_PDL = True
_cache = {}


def _gview(addr, elem_off, n, align):
    ptr = cute.make_ptr(Float32, addr + elem_off * 4, _GMEM, assumed_align=align)
    return cute.make_tensor(ptr, cute.make_layout((n,)))


@cute.jit
def _load4(dst: cute.Tensor, addr: Int64, elem_off: Int64):
    cute.autovec_copy(_gview(addr, elem_off, 4, 16), dst)


def _warp_sum(vals):
    offset = 16
    while offset >= 1:
        vals = [v + cute.arch.shuffle_sync_bfly(v, offset=offset) for v in vals]
        offset //= 2
    return vals


class _ForwardCooperative:
    def __init__(self, d, warps_per_row):
        self.d = d
        self.warps_per_row = warps_per_row

    @cute.jit
    def __call__(self, mX, mG, mY, mR, eps: Float32, stream):
        self.kernel(mX, mG, mY, mR, eps).launch(
            grid=[mX.shape[0], 1, 1],
            block=[self.warps_per_row * 32, 1, 1],
            smem=self.warps_per_row * 4 + 64,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mX, mG, mY, mR, eps: Float32):
        D = self.d
        WPS = self.warps_per_row
        NV = D // (WPS * 32 * _VEC)
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        warp = tidx // 32
        xaddr = mX.iterator.toint()
        gaddr = mG.iterator.toint()
        yaddr = mY.iterator.toint()
        base = Int64(row) * Int64(D)

        xs = []
        gs = []
        sq = Float32(0.0)
        for v in cutlass.range_constexpr(NV):
            col = (warp * NV * 32 + v * 32 + lane) * _VEC
            xv = cute.make_rmem_tensor((_VEC,), Float32)
            gv = cute.make_rmem_tensor((_VEC,), Float32)
            _load4(xv, xaddr, base + Int64(col))
            _load4(gv, gaddr, Int64(col))
            xs.append(xv)
            gs.append(gv)
            for j in cutlass.range_constexpr(_VEC):
                sq = sq + xv[j] * xv[j]
        sq = _warp_sum([sq])[0]
        smem = cutlass.utils.SmemAllocator()
        partial = smem.allocate_tensor(Float32, cute.make_layout((WPS,)), byte_alignment=16)
        if lane == 0:
            partial[warp] = sq
        cute.arch.sync_threads()

        total = Float32(0.0)
        for w in cutlass.range_constexpr(WPS):
            total = total + partial[w]
        r = cute.math.rsqrt(total / Float32(D) + eps, fastmath=True)
        if warp == 0 and lane == 0:
            mR[row] = r
        for v in cutlass.range_constexpr(NV):
            col = (warp * NV * 32 + v * 32 + lane) * _VEC
            out = cute.make_rmem_tensor((_VEC,), Float32)
            for j in cutlass.range_constexpr(_VEC):
                out[j] = xs[v][j] * r * gs[v][j]
            cute.autovec_copy(out, _gview(yaddr, base + Int64(col), _VEC, 16))


def _fake(shape, align=16):
    return cute.runtime.make_fake_compact_tensor(
        Float32, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=align
    )


def _get_forward(d, warps_per_row):
    if warps_per_row < 2:  # one warp per row is not supported
        raise ValueError(
            f"forward_warp_row: warps_per_row {warps_per_row} < 2 (one warp per row is not supported)"
        )
    key = ("fwd", d, warps_per_row)
    fn = _cache.get(key)
    if fn is None:
        m = cute.sym_int()
        op = _ForwardCooperative(d, warps_per_row)
        fn = cute.compile(
            op,
            _fake((m, d)),
            _fake((d,)),
            _fake((m, d)),
            _fake((m,)),
            Float32(1e-6),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _cache[key] = fn
    return fn


def forward(x, g, eps, y, rstd):
    rows, d = int(x.shape[0]), int(x.shape[1])
    warps = 1
    if d == 768:
        warps = 2
    elif d >= 1280:
        warps = 2 if d == 1280 else 8 if d == 2048 and rows * d * 8 >= (400 << 20) else 4
    _get_forward(d, warps)(x, g, y, rstd, float(eps))
