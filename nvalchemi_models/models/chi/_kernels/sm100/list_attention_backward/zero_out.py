# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

NT = 256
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
def zero_rows(
    mX: cute.Tensor, P: Int32, H: Int32, R, s0: Int64, s1: Int64, s2: Int64, bl, gl, tidx
):
    nv = Int64(P) * Int64(H) * Int64(R) * Int64(DH_ // 8)
    t0 = Int64(bl) * Int64(NT) + Int64(tidx)
    step = Int64(gl) * Int64(NT)
    z8 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
    z8.fill(0.0)
    for it in cutlass.range(Int32((nv - t0 + step - Int64(1)) // step)):
        v = t0 + Int64(it) * step
        row = v // Int64(DH_ // 8)
        c8 = (v - row * Int64(DH_ // 8)) * Int64(8)
        ph = row // Int64(R)
        n = row - ph * Int64(R)
        p = ph // Int64(H)
        h = ph - p * Int64(H)
        cute.autovec_copy(
            z8,
            cute.make_tensor(
                gptr(mX, p * s0 + h * s1 + n * s2 + c8, BFloat16, 16), cute.make_layout(8)
            ),
        )


@cute.jit
def zero_f32(mX: cute.Tensor, n: Int64, bl, gl, tidx):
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
def k_zero_all(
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
    H: Int32,
    NR,
    N,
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
    gq: Int32,
    gk: Int32,
    g0: Int32,
    g1: Int32,
    g2: Int32,
    g3: Int32,
    g4: Int32,
    g5: Int32,
    g6: Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    b1 = gq
    b2 = b1 + gk
    b3 = b2 + gk
    b4 = b3 + g0
    b5 = b4 + g1
    b6 = b5 + g2
    b7 = b6 + g3
    b8 = b7 + g4
    b9 = b8 + g5
    if bx < b1:
        zero_rows(mDq, P, H, NR, sq0, sq1, sq2, bx, gq, tidx)
    elif bx < b2:
        zero_rows(mDk, P, H, N, sk0, sk1, sk2, bx - b1, gk, tidx)
    elif bx < b3:
        zero_rows(mDv, P, H, N, sv0, sv1, sv2, bx - b2, gk, tidx)
    elif bx < b4:
        zero_f32(mF0, n0, bx - b3, g0, tidx)
    elif bx < b5:
        zero_f32(mF1, n1, bx - b4, g1, tidx)
    elif bx < b6:
        zero_f32(mF2, n2, bx - b5, g2, tidx)
    elif bx < b7:
        zero_f32(mF3, n3, bx - b6, g3, tidx)
    elif bx < b8:
        zero_f32(mF4, n4, bx - b7, g4, tidx)
    elif bx < b9:
        zero_f32(mF5, n5, bx - b8, g5, tidx)
    else:
        zero_f32(mF6, n6, bx - b9, g6, tidx)


@cute.jit
def host(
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
    H: Int32,
    NR,
    N,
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
    gq: Int32,
    gk: Int32,
    g0: Int32,
    g1: Int32,
    g2: Int32,
    g3: Int32,
    g4: Int32,
    g5: Int32,
    g6: Int32,
    stream: cuda.CUstream,
):
    k_zero_all(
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
        P,
        H,
        NR,
        N,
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
        gq,
        gk,
        g0,
        g1,
        g2,
        g3,
        g4,
        g5,
        g6,
    ).launch(
        grid=(gq + gk + gk + g0 + g1 + g2 + g3 + g4 + g5 + g6, 1, 1),
        block=(NT, 1, 1),
        stream=stream,
    )


def _fake(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int(),), assumed_align=align)


def _compiled():
    fn = _COMPILED.get(0)
    if fn is None:
        from cutlass.cute.runtime import make_fake_stream

        fakes = [_fake(BFloat16, 16) for _ in range(3)] + [_fake(Float32, 16) for _ in range(7)]
        fn = cute.compile(
            host,
            *fakes,
            Int32(1),
            Int32(1),
            Int64(1),
            Int64(1),
            *[Int64(1)] * 9,
            *[Int64(1)] * 7,
            *[Int32(1)] * 9,
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
        _COMPILED[0] = fn
    return fn


_NSM = {}
_I32 = (1 << 31) - 1
_VIEWS = {}


def _nsm(dev):
    n = _NSM.get(dev)
    if n is None:
        n = _NSM[dev] = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return n


def _rows_view(t):
    key = (tuple(t.shape), tuple(t.stride()), t.dtype)
    hit = _VIEWS.get(key)
    if hit is None:
        if t.dtype != torch.bfloat16 or t.dim() != 4 or t.shape[3] != DH_ or t.stride(3) != 1:
            raise ValueError(
                "zero_out: expected a (P, H, R, 128) bf16 view with a unit-stride last dim"
            )
        if any(s % 8 for s in t.stride()[:3]):
            raise ValueError("zero_out: bf16 rows must be 16-byte aligned")
        span = 1 + sum((sz - 1) * st for sz, st in zip(t.shape, t.stride())) if t.numel() else 1
        hit = _VIEWS[key] = (span, tuple(int(s) for s in t.stride()[:3]))
    if t.data_ptr() % 16:
        raise ValueError("zero_out: bf16 rows must be 16-byte aligned")
    return t.as_strided((min(hit[0], _I32),), (1,)), hit[1]


def _flat(t):
    if t.dtype != torch.float32 or not t.is_contiguous() or t.data_ptr() % 16:
        raise ValueError("zero_out: fp32 outputs must be contiguous and 16-byte aligned")
    return (
        t.as_strided((min(t.numel(), _I32),), (1,))
        if t.numel()
        else torch.empty(4, dtype=torch.float32, device=t.device)
    )


def _grid(nwork, nsm):
    return max(1, min(-(-int(nwork) // NT), 8 * nsm))


def run(dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos, keep_acc=False, extra=()):
    """Every logical element of the eight backward outputs := 0 (dq dk dv bf16 strided views, the rest fp32 contiguous)."""
    P, H, NR, _ = (int(s) for s in dq.shape)
    N = int(dk.shape[2])
    fq, sq = _rows_view(dq)
    fk, sk = _rows_view(dk)
    fv, sv = _rows_view(dv)
    if len(extra) > 2:
        raise ValueError("zero_out: at most two extra fp32 outputs")
    flats = [dgq, dgk, dparams, d_nbr_disp, dpos] + list(extra) + [dpos] * (2 - len(extra))
    ns = [int(t.numel()) for t in flats]
    if keep_acc:
        ns[3] = ns[4] = 0
    for e_ in range(len(extra), 2):
        ns[5 + e_] = 0
    ff = [_flat(t) for t in flats]
    nsm = _nsm(dq.device)
    gq = _grid(P * H * NR * (DH_ // 8), nsm)
    gk = _grid(P * H * N * (DH_ // 8), nsm)
    gs = [_grid(max(n // 4, 1), nsm) for n in ns]
    stream = cuda.CUstream(int(torch.cuda.current_stream(dq.device).cuda_stream))
    _compiled()(fq, fk, fv, *ff, P, H, NR, N, *sq, *sk, *sv, *ns, gq, gk, *gs, stream)
