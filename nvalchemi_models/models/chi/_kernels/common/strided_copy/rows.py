# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""(head, row)-strided ROW copy / convert of up to three planes per launch, with zero head padding: the shared copy kernel of the H / A tiles glue."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
I32 = cutlass.Int32
I64 = cutlass.Int64
GMEM = cute.AddressSpace.gmem
HDK = 12
NATIVE_HEADS = (4, 8, 12)
DHD = 128
NT = 128
RB = 16
VW = 4
_DT = {torch.float32: F32, torch.bfloat16: BF16}


@cute.jit
def _plane(src: cute.Pointer, dst: cute.Pointer, h: I32, bx: I32, tid: I32, HS: I32, N: I32, ssh: I64, ssr: I64, sdh: I64, sdr: I64,
           C: cutlass.Constexpr, VEC: cutlass.Constexpr):  # fmt: skip
    """Head ``h`` of one plane: rows of ``dst`` <- ``src`` converted (zeros for ``h >= HS``)."""
    if cutlass.const_expr(C == DHD and VEC):
        g = tid % (DHD // VW)
        rr = tid // (DHD // VW)
        for j in cutlass.range_constexpr(RB // (NT * VW // DHD)):
            r = bx * RB + j * (NT * VW // DHD) + rr
            if r < N:
                mD = cute.make_tensor(
                    dst + cute.assume(I64(h) * sdh + I64(r) * sdr + I64(VW * g), divby=VW),
                    cute.make_layout(VW),
                )
                v = cute.make_rmem_tensor(cute.make_layout(VW), src.dtype)
                if h < HS:
                    v.store(
                        cute.make_tensor(
                            src + cute.assume(I64(h) * ssh + I64(r) * ssr + I64(VW * g), divby=VW),
                            cute.make_layout(VW),
                        ).load()
                    )
                else:
                    v.fill(0.0)
                mD.store(v.load().to(mD.element_type))
    elif cutlass.const_expr(C == DHD):
        mS = cute.make_tensor(src + I64(h) * ssh, cute.make_layout((N, DHD), stride=(ssr, 1)))
        mD = cute.make_tensor(dst + I64(h) * sdh, cute.make_layout((N, DHD), stride=(sdr, 1)))
        for j in cutlass.range_constexpr(RB):
            r = bx * RB + j
            if r < N:
                if h < HS:
                    mD[r, tid] = mS[r, tid].to(mD.element_type)
                else:
                    mD[r, tid] = F32(0.0).to(mD.element_type)
    else:
        mS = cute.make_tensor(src + I64(h) * ssh, cute.make_layout(N, stride=ssr))
        mD = cute.make_tensor(dst + I64(h) * sdh, cute.make_layout(N, stride=sdr))
        r = bx * NT + tid
        if r < N:
            if h < HS:
                mD[r] = mS[r].to(mD.element_type)
            else:
                mD[r] = F32(0.0).to(mD.element_type)


@cute.kernel
def _cvt_kernel(s0: cute.Pointer, s1: cute.Pointer, s2: cute.Pointer, d0: cute.Pointer, d1: cute.Pointer, d2: cute.Pointer, HS: I32,
                N: I32, ssh: I64, ssr: I64, sdh: I64, sdr: I64, NPL: cutlass.Constexpr, C: cutlass.Constexpr, VEC: cutlass.Constexpr):  # fmt: skip
    bx, h, z = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    srcs, dsts = (s0, s1, s2), (d0, d1, d2)
    for i in cutlass.range_constexpr(NPL):
        if z == i:
            _plane(srcs[i], dsts[i], h, bx, tid, HS, N, ssh, ssr, sdh, sdr, C, VEC)


def _make_host(npl: int, c: int, vec: bool):
    """The host function of ``npl`` planes of ``c`` columns, scalar or ``VW``-wide (all compiled in)."""

    @cute.jit
    def _host(s0: cute.Pointer, s1: cute.Pointer, s2: cute.Pointer, d0: cute.Pointer, d1: cute.Pointer, d2: cute.Pointer, HS: I32, H: I32,
              N: I32, ssh: I64, ssr: I64, sdh: I64, sdr: I64, stream: cuda.CUstream):  # fmt: skip
        gx = (N + RB - 1) // RB if c == DHD else (N + NT - 1) // NT
        _cvt_kernel(s0, s1, s2, d0, d1, d2, HS, N, ssh, ssr, sdh, sdr, npl, c, vec).launch(
            grid=[gx, H, npl], block=[NT, 1, 1], stream=stream
        )

    return _host


_COMPILED: dict = {}


def cvt(srcs, dsts, hs, h, n, ss, sd, c=DHD):
    """``dsts[i][head, row, :c] <- srcs[i]`` for heads ``< hs`` (zeros for ``hs <= head < h``), one launch; ``ss`` / ``sd`` = the (head, row) element strides shared by the sources / destinations (dh stride 1)."""
    st, dt = _DT[srcs[0].dtype], _DT[dsts[0].dtype]
    npl = len(srcs)
    vec = (
        c == DHD
        and all(t.data_ptr() % (VW * t.element_size()) == 0 for t in (*srcs, *dsts))
        and all(x % VW == 0 for x in (*ss, *sd))
    )
    sp = [
        make_ptr(st, t.data_ptr(), GMEM, assumed_align=t.element_size() * (VW if vec else 1))
        for t in srcs
    ]
    dp = [
        make_ptr(dt, t.data_ptr(), GMEM, assumed_align=t.element_size() * (VW if vec else 1))
        for t in dsts
    ]
    sp += [sp[0]] * (3 - npl)
    dp += [dp[0]] * (3 - npl)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = [*sp, *dp, int(hs), int(h), int(n), int(ss[0]), int(ss[1]), int(sd[0]), int(sd[1])]
    key = (st, dt, npl, c, vec)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = _COMPILED[key] = cute.compile(_make_host(npl, c, vec), *args, stream)
    fn(*args, stream)


def groups(ts):
    """Consecutive tensors of equal dtype and (head, row) strides: one launch each group."""
    out = []
    for t in ts:
        if out and out[-1][0].dtype == t.dtype and out[-1][0].stride() == t.stride():
            out[-1].append(t)
        else:
            out.append([t])
    return out
