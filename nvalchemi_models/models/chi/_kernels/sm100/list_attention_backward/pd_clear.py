# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

NT = 128
DH_ = 128
_COMPILED = {}


@cute.jit
def gptr(t: cute.Tensor, off_elems, dtype: cutlass.Constexpr, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        dtype,
        t.iterator.toint() + off_elems * Int64(dtype.width // 8),
        t.memspace,
        assumed_align=align,
    )


@cute.jit
def zero_flat(mX: cute.Tensor, n: Int64, bl, gl, tidx):
    n4 = n // Int64(4)
    t0 = Int64(bl) * Int64(NT) + Int64(tidx)
    step = Int64(gl) * Int64(NT)
    z4 = cute.make_rmem_tensor(cute.make_layout(4), Float32)
    z4.fill(0.0)
    for it in cutlass.range(Int32((n4 - t0 + step - Int64(1)) // step)):
        v = t0 + Int64(it) * step
        cute.autovec_copy(
            z4, cute.make_tensor(gptr(mX, v * Int64(4), Float32, 16), cute.make_layout(4))
        )
    if t0 < n - n4 * Int64(4):
        (mX.iterator + (n4 * Int64(4) + t0)).store(Float32(0.0))


@cute.kernel
def k_clear7(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mF0: cute.Tensor,
    mF1: cute.Tensor,
    mF2: cute.Tensor,
    mF3: cute.Tensor,
    mF4: cute.Tensor,
    mF5: cute.Tensor,
    mF6: cute.Tensor,
    NR: Int32,
    N: Int32,
    RB: Int32,
    sq0: Int64,
    sq1: Int64,
    sq2: Int64,
    sk0: Int64,
    sk1: Int64,
    sk2: Int64,
    sv0: Int64,
    sv1: Int64,
    sv2: Int64,
    n0: Int64,
    n1: Int64,
    n2: Int64,
    n3: Int64,
    n4: Int64,
    n5: Int64,
    n6: Int64,
    gf: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, h, pw = cute.arch.block_idx()
    p = pw // 3
    w = pw - p * 3
    if bx < RB:
        r = bx * 8 + tidx // 16
        c8 = Int64((tidx % 16) * 8)
        z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
        z8.fill(0.0)
        if w == 0:
            if r < NR:
                cute.autovec_copy(
                    z8,
                    cute.make_tensor(
                        gptr(
                            mDq, Int64(p) * sq0 + Int64(h) * sq1 + Int64(r) * sq2 + c8, BFloat16, 16
                        ),
                        cute.make_layout(8),
                    ),
                )
        elif w == 1:
            if r < N:
                cute.autovec_copy(
                    z8,
                    cute.make_tensor(
                        gptr(
                            mDk, Int64(p) * sk0 + Int64(h) * sk1 + Int64(r) * sk2 + c8, BFloat16, 16
                        ),
                        cute.make_layout(8),
                    ),
                )
        else:
            if r < N:
                cute.autovec_copy(
                    z8,
                    cute.make_tensor(
                        gptr(
                            mDv, Int64(p) * sv0 + Int64(h) * sv1 + Int64(r) * sv2 + c8, BFloat16, 16
                        ),
                        cute.make_layout(8),
                    ),
                )
    else:
        _, gy, gz = cute.arch.grid_dim()
        fb = (bx - RB) + gf * (h + gy * pw)
        gl = gf * gy * gz
        zero_flat(mF0, n0, fb, gl, tidx)
        zero_flat(mF1, n1, fb, gl, tidx)
        zero_flat(mF2, n2, fb, gl, tidx)
        zero_flat(mF3, n3, fb, gl, tidx)
        zero_flat(mF4, n4, fb, gl, tidx)
        zero_flat(mF5, n5, fb, gl, tidx)
        zero_flat(mF6, n6, fb, gl, tidx)


@cute.jit
def host7(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mF0: cute.Tensor,
    mF1: cute.Tensor,
    mF2: cute.Tensor,
    mF3: cute.Tensor,
    mF4: cute.Tensor,
    mF5: cute.Tensor,
    mF6: cute.Tensor,
    P: Int32,
    HC: Int32,
    NR: Int32,
    N: Int32,
    RB: Int32,
    sq0: Int64,
    sq1: Int64,
    sq2: Int64,
    sk0: Int64,
    sk1: Int64,
    sk2: Int64,
    sv0: Int64,
    sv1: Int64,
    sv2: Int64,
    n0: Int64,
    n1: Int64,
    n2: Int64,
    n3: Int64,
    n4: Int64,
    n5: Int64,
    n6: Int64,
    gf: Int32,
    stream: cuda.CUstream,
):
    k_clear7(
        mDq,
        mDk,
        mDv,
        mF0,
        mF1,
        mF2,
        mF3,
        mF4,
        mF5,
        mF6,
        NR,
        N,
        RB,
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk2,
        sv0,
        sv1,
        sv2,
        n0,
        n1,
        n2,
        n3,
        n4,
        n5,
        n6,
        gf,
    ).launch(grid=(RB + gf, HC, P * 3), block=(NT, 1, 1), stream=stream)


@cute.kernel
def k_clear5(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mF0: cute.Tensor,
    mF1: cute.Tensor,
    mF2: cute.Tensor,
    mF3: cute.Tensor,
    mF4: cute.Tensor,
    NR: Int32,
    N: Int32,
    RB: Int32,
    sq0: Int64,
    sq1: Int64,
    sq2: Int64,
    sk0: Int64,
    sk1: Int64,
    sk2: Int64,
    sv0: Int64,
    sv1: Int64,
    sv2: Int64,
    n0: Int64,
    n1: Int64,
    n2: Int64,
    n3: Int64,
    n4: Int64,
    gf: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, h, pw = cute.arch.block_idx()
    p = pw // 3
    w = pw - p * 3
    if bx < RB:
        r = bx * 8 + tidx // 16
        c8 = Int64((tidx % 16) * 8)
        z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
        z8.fill(0.0)
        if w == 0:
            if r < NR:
                cute.autovec_copy(
                    z8,
                    cute.make_tensor(
                        gptr(
                            mDq, Int64(p) * sq0 + Int64(h) * sq1 + Int64(r) * sq2 + c8, BFloat16, 16
                        ),
                        cute.make_layout(8),
                    ),
                )
        elif w == 1:
            if r < N:
                cute.autovec_copy(
                    z8,
                    cute.make_tensor(
                        gptr(
                            mDk, Int64(p) * sk0 + Int64(h) * sk1 + Int64(r) * sk2 + c8, BFloat16, 16
                        ),
                        cute.make_layout(8),
                    ),
                )
        else:
            if r < N:
                cute.autovec_copy(
                    z8,
                    cute.make_tensor(
                        gptr(
                            mDv, Int64(p) * sv0 + Int64(h) * sv1 + Int64(r) * sv2 + c8, BFloat16, 16
                        ),
                        cute.make_layout(8),
                    ),
                )
    else:
        _, gy, gz = cute.arch.grid_dim()
        fb = (bx - RB) + gf * (h + gy * pw)
        gl = gf * gy * gz
        zero_flat(mF0, n0, fb, gl, tidx)
        zero_flat(mF1, n1, fb, gl, tidx)
        zero_flat(mF2, n2, fb, gl, tidx)
        zero_flat(mF3, n3, fb, gl, tidx)
        zero_flat(mF4, n4, fb, gl, tidx)


@cute.jit
def host5(
    mDq: cute.Tensor,
    mDk: cute.Tensor,
    mDv: cute.Tensor,
    mF0: cute.Tensor,
    mF1: cute.Tensor,
    mF2: cute.Tensor,
    mF3: cute.Tensor,
    mF4: cute.Tensor,
    P: Int32,
    HC: Int32,
    NR: Int32,
    N: Int32,
    RB: Int32,
    sq0: Int64,
    sq1: Int64,
    sq2: Int64,
    sk0: Int64,
    sk1: Int64,
    sk2: Int64,
    sv0: Int64,
    sv1: Int64,
    sv2: Int64,
    n0: Int64,
    n1: Int64,
    n2: Int64,
    n3: Int64,
    n4: Int64,
    gf: Int32,
    stream: cuda.CUstream,
):
    k_clear5(
        mDq,
        mDk,
        mDv,
        mF0,
        mF1,
        mF2,
        mF3,
        mF4,
        NR,
        N,
        RB,
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk2,
        sv0,
        sv1,
        sv2,
        n0,
        n1,
        n2,
        n3,
        n4,
        gf,
    ).launch(grid=(RB + gf, HC, P * 3), block=(NT, 1, 1), stream=stream)


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _compiled7():
    fn = _COMPILED.get(7)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(BFloat16, 16) for _ in range(3)] + [_fake(Float32, 16) for _ in range(7)]
        fn = _COMPILED[7] = cute.compile(
            host7,
            *fakes,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            *[Int64(8)] * 9,
            *[Int64(1)] * 7,
            Int32(1),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
    return fn


def _compiled5():
    fn = _COMPILED.get(5)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(BFloat16, 16) for _ in range(3)] + [_fake(Float32, 16) for _ in range(5)]
        fn = _COMPILED[5] = cute.compile(
            host5,
            *fakes,
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            Int32(1),
            *[Int64(8)] * 9,
            *[Int64(1)] * 5,
            Int32(1),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
    return fn


_I32 = (1 << 31) - 1


def _rows(t):
    if (
        t.dtype != torch.bfloat16
        or t.dim() != 4
        or t.shape[3] != DH_
        or t.stride(3) != 1
        or any(s % 8 for s in t.stride()[:3])
        or t.data_ptr() % 16
    ):
        raise ValueError("pd_clear: expected (P, H, R, 128) bf16 views with 16-byte rows")
    span = 1 + sum((sz - 1) * st for sz, st in zip(t.shape, t.stride()))
    return t.as_strided((min(span, _I32),), (1,)), tuple(int(s) for s in t.stride()[:3])


def _flat(t):
    if t.dtype != torch.float32 or not t.is_contiguous() or t.data_ptr() % 16:
        raise ValueError("pd_clear: fp32 outputs must be contiguous and 16-byte aligned")
    return t.as_strided((max(1, min(t.numel(), _I32)),), (1,))


def run(dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos, extra=()):
    """Clear strided bf16 views and five installed fp32 outputs; optionally fuse up to two table outputs."""
    P, HC, NR, _ = (int(s) for s in dq.shape)
    N = int(dk.shape[2])
    fq, sq = _rows(dq)
    fk, sk = _rows(dk)
    fv, sv = _rows(dv)
    if len(extra) > 2:
        raise ValueError("pd_clear: at most two extra fp32 outputs")
    base = [dgq, dgk, dparams, d_nbr_disp, dpos]
    flats = base + list(extra) + [dpos] * (2 - len(extra))
    ns = [int(t.numel()) for t in flats]
    for e_ in range(len(extra), 2):
        ns[5 + e_] = 0
    rb = (max(NR, N) + 7) // 8
    planes = HC * 3 * P
    gf = max(1, min(((max(ns) // 4 + NT - 1) // NT + planes - 1) // planes, 64))
    stream = cuda.CUstream(int(torch.cuda.current_stream(dq.device).cuda_stream))
    if not extra:
        _compiled5()(
            fq,
            fk,
            fv,
            *[_flat(t) for t in base],
            P,
            HC,
            NR,
            N,
            rb,
            *sq,
            *sk,
            *sv,
            *ns[:5],
            gf,
            stream,
        )
    else:
        _compiled7()(
            fq, fk, fv, *[_flat(t) for t in flats], P, HC, NR, N, rb, *sq, *sk, *sv, *ns, gf, stream
        )
