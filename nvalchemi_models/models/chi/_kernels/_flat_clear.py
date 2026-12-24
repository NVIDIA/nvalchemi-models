# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact zeros in two flat fp32 outputs in ONE CuTe DSL launch (grid-stride 4-byte stores, no alignment assumption).

The one clear of the H / A list backwards' plain call: ``list_attn_bwd_bf16`` (``kernel/arch_entry.py``, cc 8 / 9) and
``list_attn_bwd_six_term_reach`` (``kernel/sm{90,80}/entry.py``) zero their ``d_nbr_disp`` / ``dpos`` with it before the kernel accumulates
into them (``d = acc + grad``). The Blackwell kernels clear the same buffers with their own CuTe launches (``sm100/pd_clear.py``, ``zero_out.py``).
It replaces ``Tensor.zero_`` there; one module shared by both bundles."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

NT = 256
MAX_BLOCKS = 1024
_COMPILED = {}
_I32 = (1 << 31) - 1


@cute.jit
def _zero(mX: cute.Tensor, n: Int64, b0, nb, tidx):
    t0 = Int64(b0) * Int64(NT) + Int64(tidx)
    step = Int64(nb) * Int64(NT)
    for it in cutlass.range(Int32((n - t0 + step - Int64(1)) // step)):
        (mX.iterator + (t0 + Int64(it) * step)).store(Float32(0.0))


@cute.kernel
def k_clear2(mA: cute.Tensor, mB: cute.Tensor, nA: Int64, nB: Int64):
    tidx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    _zero(mA, nA, bx, gx, tidx)
    _zero(mB, nB, bx, gx, tidx)


@cute.jit
def host2(
    mA: cute.Tensor, mB: cute.Tensor, nA: Int64, nB: Int64, blocks: Int32, stream: cuda.CUstream
):
    k_clear2(mA, mB, nA, nB).launch(grid=(blocks, 1, 1), block=(NT, 1, 1), stream=stream)


def _compiled():
    fn = _COMPILED.get(2)
    if fn is None:
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

        fakes = [
            make_fake_compact_tensor(Float32, (cute.sym_int(),), assumed_align=4) for _ in range(2)
        ]
        fn = _COMPILED[2] = cute.compile(
            host2,
            *fakes,
            Int64(1),
            Int64(1),
            Int32(1),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
    return fn


def _flat(t: torch.Tensor):
    if t.dtype != torch.float32 or not t.is_contiguous() or t.numel() > _I32:
        raise ValueError(
            "flat_clear: fp32 outputs must be contiguous with fewer than 2**31 elements"
        )
    return t.view(-1)


def run(a: torch.Tensor, b: torch.Tensor) -> None:
    """Zero the contiguous fp32 tensors ``a`` and ``b`` (any size, ``0`` included) on the current stream of their device."""
    na, nb = int(a.numel()), int(b.numel())
    if na == 0 and nb == 0:
        return
    blocks = max(1, min((max(na, nb) + NT - 1) // NT, MAX_BLOCKS))
    stream = cuda.CUstream(int(torch.cuda.current_stream(a.device).cuda_stream))
    fa, fb = (
        _flat(a if na else b),
        _flat(b if nb else a),
    )  # an empty output borrows the other's pointer: its count 0, never written
    _compiled()(fa, fb, na, nb, blocks, stream)
