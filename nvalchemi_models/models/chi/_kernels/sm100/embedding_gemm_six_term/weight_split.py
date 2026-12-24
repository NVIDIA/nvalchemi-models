# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weight pre-split of the x6 family: flat fp32 ``x`` -> bf16 ``hi`` / ``mid`` / ``lo`` with ``x = hi + mid + lo`` exactly."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

F32 = cutlass.Float32
BF16 = cutlass.BFloat16
SPLIT_THR = 256
_CACHE: dict = {}


@cute.kernel
def split_kernel(mX: cute.Tensor, mH: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    nv = mX.shape[0] // 8
    r8 = cute.make_rmem_tensor(cute.make_layout(8), F32)
    rh = cute.make_rmem_tensor(cute.make_layout(8), BF16)
    rm = cute.make_rmem_tensor(cute.make_layout(8), BF16)
    rl = cute.make_rmem_tensor(cute.make_layout(8), BF16)
    for v in cutlass.range(bid * SPLIT_THR + tid, nv, nblk * SPLIT_THR):
        cute.autovec_copy(cute.local_tile(mX, (8,), (v,)), r8)
        for i in cutlass.range_constexpr(8):
            x = r8[i]
            h = x.to(BF16)
            q = x - h.to(F32)
            md = q.to(BF16)
            t = q - md.to(F32)
            rh[i] = h
            rm[i] = md
            rl[i] = t.to(BF16)
        cute.autovec_copy(rh, cute.local_tile(mH, (8,), (v,)))
        cute.autovec_copy(rm, cute.local_tile(mM, (8,), (v,)))
        cute.autovec_copy(rl, cute.local_tile(mL, (8,), (v,)))


@cute.jit
def split_host(
    mX: cute.Tensor,
    mH: cute.Tensor,
    mM: cute.Tensor,
    mL: cute.Tensor,
    nblk: cutlass.Int32,
    stream: cuda.CUstream,
):
    split_kernel(mX, mH, mM, mL).launch(grid=(nblk, 1, 1), block=(SPLIT_THR, 1, 1), stream=stream)


def split(x: torch.Tensor, h: torch.Tensor, m: torch.Tensor, lo: torch.Tensor) -> None:
    """Flat contiguous fp32 ``x`` (numel % 8 == 0, 16-byte base) -> flat bf16 ``h``, ``m``, ``l`` (same element order)."""
    if x.numel() == 0:
        return
    if x.dtype != torch.float32 or x.numel() % 8 or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError("x6 split: contiguous fp32, 16-byte aligned, numel % 8 == 0")
    fn = _CACHE.get("split")
    if fn is None:
        n = cute.sym_int64(divisibility=8)
        fx = make_fake_tensor(F32, (n,), stride=(1,), assumed_align=16)
        fo = [make_fake_tensor(BF16, (n,), stride=(1,), assumed_align=16) for _ in range(3)]
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(split_host, fx, *fo, cutlass.Int32(1), stream, options="--enable-tvm-ffi")
        _CACHE["split"] = fn
    nv = x.numel() // 8
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    nblk = max(1, min(-(-nv // SPLIT_THR), sms * 8))
    fn(x.view(-1), h.view(-1), m.view(-1), lo.view(-1), nblk)
