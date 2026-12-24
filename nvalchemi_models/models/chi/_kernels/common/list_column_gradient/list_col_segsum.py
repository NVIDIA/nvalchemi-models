# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The image list's COLUMN gradient as a deterministic segmented sum: ONE CuTe DSL launch, no atomics."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

__all__ = ["available", "run", "segsum", "supports"]

WARPS = 4
SEARCH_STEPS = 32


@cute.jit
def _lower_bound(mKey: cute.Tensor, M: Int32, target: Int32) -> Int32:
    """First k in [0, M) with keys[k] >= target (M when none): a fixed-trip halving search."""
    lo = Int32(0)
    n = M
    for _ in cutlass.range_constexpr(SEARCH_STEPS):
        if n > Int32(0):
            half = n >> 1
            if mKey[lo + half] < target:
                lo = lo + half + 1
                n = n - half - 1
            else:
                n = half
    return lo


@cute.kernel
def _segsum_kernel(
    mKey: cute.Tensor, mPerm: cute.Tensor, mG: cute.Tensor, mOut: cute.Tensor, M: Int32, S: Int32
):
    bid, _, _ = cute.arch.block_idx()
    warp = cute.arch.warp_idx()
    lane = cute.arch.lane_idx()
    s = bid * WARPS + warp
    if s < S:
        lo = _lower_bound(mKey, M, s)
        hi = _lower_bound(mKey, M, s + 1)
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        a2 = Float32(0.0)
        for k in cutlass.range(lo + lane, hi, 32):
            idx = mPerm[k]
            a0 = a0 + mG[idx, 0]
            a1 = a1 + mG[idx, 1]
            a2 = a2 + mG[idx, 2]
        for o in cutlass.range_constexpr(5):
            a0 = a0 + cute.arch.shuffle_sync_bfly(a0, offset=16 >> o)
            a1 = a1 + cute.arch.shuffle_sync_bfly(a1, offset=16 >> o)
            a2 = a2 + cute.arch.shuffle_sync_bfly(a2, offset=16 >> o)
        if lane == 0:
            mOut[s, 0] = a0
            mOut[s, 1] = a1
            mOut[s, 2] = a2


@cute.jit
def _host(
    mKey: cute.Tensor,
    mPerm: cute.Tensor,
    mG: cute.Tensor,
    mOut: cute.Tensor,
    M: Int32,
    S: Int32,
    stream,
):
    _segsum_kernel(mKey, mPerm, mG, mOut, M, S).launch(
        grid=[(S + WARPS - 1) // WARPS, 1, 1], block=[32 * WARPS, 1, 1], stream=stream
    )


_CACHE: dict = {}


def _compiled():
    fn = _CACHE.get("fn")
    if fn is None:
        m, s = cute.sym_int(), cute.sym_int()
        fkey = make_fake_tensor(Int32, (m,), stride=(1,), assumed_align=4)
        fperm = make_fake_tensor(Int64, (m,), stride=(1,), assumed_align=8)
        fg = make_fake_tensor(Float32, (m, 3), stride=(3, 1), assumed_align=4)
        fout = make_fake_tensor(Float32, (s, 3), stride=(3, 1), assumed_align=4)
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        fn = cute.compile(
            _host, fkey, fperm, fg, fout, Int32(1), Int32(1), stream, options="--enable-tvm-ffi"
        )
        _CACHE["fn"] = fn
    return fn


def available() -> bool:
    """The DSL imported (this module did) and a CUDA device is present."""
    return torch.cuda.is_available()


def supports(keys: torch.Tensor, perm: torch.Tensor, grad: torch.Tensor, n_out: int) -> bool:
    """Whether :func:`run` takes these inputs (else the caller runs its torch path)."""
    m = int(keys.numel())
    return (
        keys.is_cuda
        and keys.dtype == torch.int32
        and perm.dtype == torch.int64
        and grad.dtype == torch.float32
        and perm.device == keys.device == grad.device
        and keys.dim() == 1
        and tuple(perm.shape) == (m,)
        and tuple(grad.shape) == (m, 3)
        and keys.is_contiguous()
        and perm.is_contiguous()
        and grad.is_contiguous()
        and 0 < m < 2**31 - 64
        and 0 < int(n_out) < 2**31 - 64
    )


def run(keys: torch.Tensor, perm: torch.Tensor, grad: torch.Tensor, out: torch.Tensor) -> None:
    """Destination-passing entry (contract in the module docstring)."""
    s = int(out.shape[0])
    if not supports(keys, perm, grad, s):
        raise ValueError(
            f"list_col_segsum: unsupported inputs (keys {tuple(keys.shape)} {keys.dtype}, perm {perm.dtype}, grad "
            f"{tuple(grad.shape)} {grad.dtype}; see supports())"
        )
    if (
        out.dtype != torch.float32
        or tuple(out.shape) != (s, 3)
        or not out.is_contiguous()
        or out.device != keys.device
    ):
        raise ValueError(
            f"list_col_segsum: out must be a contiguous ({s}, 3) fp32 tensor on {keys.device}"
        )
    _compiled()(keys, perm, grad, out, int(keys.numel()), s)


def segsum(keys: torch.Tensor, perm: torch.Tensor, grad: torch.Tensor, n_out: int) -> torch.Tensor:
    """Allocating wrapper: ``(n_out, 3)`` fp32."""
    out = torch.empty((int(n_out), 3), dtype=torch.float32, device=keys.device)
    run(keys, perm, grad, out)
    return out
