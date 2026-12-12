# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The annotated Wigner expressions and packed adjoint mappings are adapted from
# FairChem's MIT-licensed wigner_conv1_fused_bwd_kernel in
# src/fairchem/core/models/uma/triton/kernels.py.
# Upstream: https://github.com/FAIR-Chem/fairchem
# Release: fairchem_core-2.23.0.
# Source revision: db9b17fc6eff8bd167fc2174fddc8f43bab34629.
# Original FairChem portions remain MIT; NVIDIA modifications are licensed under
# Apache-2.0. NVIDIA CuTe memory operations, layouts,
# atomics, reductions, and launch schedules retain the file license.
# See .licenses/FairChem-MIT.txt.

"""SM80/SM90 warp-owned UMA-S Wigner-producer adjoint.

Four warps share a CTA but never share an edge: each warp owns one edge and
each lane streams four channels.  Degree blocks are completed one at a time,
so dW needs at most 25 live accumulators and no CTA-wide partial buffer or
barrier.  The equations and relaxed GPU grad-x atomics match production.
"""

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream  # noqa: TC002 - CuTe inspects this type

from nvalchemi_models.models.uma._kernels.common._fairchem_wigner import (
    _degree_one_rotation,
    _degree_one_transpose_adjoint,
)

_CHANNELS = 128
_CHANNELS_PER_LANE = 4
_DOUBLED_CHANNELS = 256
_FULL_ROWS = 9
_WARPS_PER_CTA = 4
_THREADS = 128


@cute.jit
def _store_warp_sum(
    grad_wigner: cute.Tensor,
    edge: cutlass.Int32,
    lane: cutlass.Int32,
    entry: int,
    value: cutlass.Float32,
    *,
    loc: Any = None,
    ip: Any = None,
) -> None:
    """Reduce one edge-local dW value and distribute its scalar store."""
    reduced = cute.arch.warp_reduction_sum(
        value,
        threads_in_group=32,
        loc=loc,
        ip=ip,
    )
    if lane == entry % 32:
        grad_wigner[(edge, entry)] = reduced


@cute.jit
def _degree_zero(
    gm0: cute.Tensor,
    wigner: cute.Tensor,
    radial: cute.Tensor,
    x: cute.Tensor,
    grad_x: cute.Tensor,
    grad_wigner: cute.Tensor,
    grad_radial: cute.Tensor,
    edge: cutlass.Int32,
    source: cutlass.Int32,
    target: cutlass.Int32,
    lane: cutlass.Int32,
    *,
    loc: Any = None,
    ip: Any = None,
) -> None:
    w00 = wigner[(edge, 0)]
    dw00 = cutlass.Float32(0.0)
    for channel_group in cutlass.range_constexpr(_CHANNELS_PER_LANE):
        channel = lane + channel_group * 32
        xs = x[(source, 0, channel)]
        xt = x[(target, 0, channel)]
        ys = w00 * xs
        yt = w00 * xt
        gs = gm0[(edge, channel)]
        gt = gm0[(edge, _CHANNELS + channel)]
        rs = radial[(edge, channel)]
        rt = radial[(edge, _CHANNELS + channel)]
        grad_radial[(edge, channel)] = gs * ys
        grad_radial[(edge, _CHANNELS + channel)] = gt * yt
        gys = gs * rs
        gyt = gt * rt
        source_offset = source * (_FULL_ROWS * _CHANNELS) + channel
        target_offset = target * (_FULL_ROWS * _CHANNELS) + channel
        cute.arch.atomic_add(
            grad_x.iterator + source_offset,
            w00 * gys,
            sem="relaxed",
            scope="gpu",
        )
        cute.arch.atomic_add(
            grad_x.iterator + target_offset,
            w00 * gyt,
            sem="relaxed",
            scope="gpu",
        )
        dw00 += gys * xs + gyt * xt
    _store_warp_sum(grad_wigner, edge, lane, 0, dw00)


@cute.jit
def _degree_one(
    gm0: cute.Tensor,
    gm1: cute.Tensor,
    wigner: cute.Tensor,
    radial: cute.Tensor,
    x: cute.Tensor,
    grad_x: cute.Tensor,
    grad_wigner: cute.Tensor,
    grad_radial: cute.Tensor,
    edge: cutlass.Int32,
    source: cutlass.Int32,
    target: cutlass.Int32,
    lane: cutlass.Int32,
    *,
    loc: Any = None,
    ip: Any = None,
) -> None:
    w11 = wigner[(edge, 1)]
    w12 = wigner[(edge, 2)]
    w13 = wigner[(edge, 3)]
    w21 = wigner[(edge, 4)]
    w22 = wigner[(edge, 5)]
    w23 = wigner[(edge, 6)]
    w31 = wigner[(edge, 7)]
    w32 = wigner[(edge, 8)]
    w33 = wigner[(edge, 9)]
    dw = cute.make_rmem_tensor((9,), cutlass.Float32)
    dw.fill(0.0)

    for channel_group in cutlass.range_constexpr(_CHANNELS_PER_LANE):
        channel = lane + channel_group * 32
        x1s = x[(source, 1, channel)]
        x2s = x[(source, 2, channel)]
        x3s = x[(source, 3, channel)]
        x1t = x[(target, 1, channel)]
        x2t = x[(target, 2, channel)]
        x3t = x[(target, 3, channel)]
        y1s, y2s, y3s = _degree_one_rotation(
            w11, w12, w13, w21, w22, w23, w31, w32, w33, x1s, x2s, x3s
        )
        y1t, y2t, y3t = _degree_one_rotation(
            w11, w12, w13, w21, w22, w23, w31, w32, w33, x1t, x2t, x3t
        )

        # SPDX-SnippetBegin
        # SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
        # SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
        # SPDX-License-Identifier: MIT AND Apache-2.0
        # Retained degree-one packed radial-gradient and L-row adjoint mapping.
        gm1s = gm0[(edge, 1 * _DOUBLED_CHANNELS + channel)]
        gm1t = gm0[(edge, 1 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        gm3s = gm1[(edge, 0 * _DOUBLED_CHANNELS + channel)]
        gm3t = gm1[(edge, 0 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        gm5s = gm1[(edge, 2 * _DOUBLED_CHANNELS + channel)]
        gm5t = gm1[(edge, 2 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        r1s = radial[(edge, 1 * _DOUBLED_CHANNELS + channel)]
        r1t = radial[(edge, 1 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        r3s = radial[(edge, 3 * _DOUBLED_CHANNELS + channel)]
        r3t = radial[(edge, 3 * _DOUBLED_CHANNELS + _CHANNELS + channel)]

        grad_radial[(edge, 1 * _DOUBLED_CHANNELS + channel)] = gm1s * y2s
        grad_radial[(edge, 1 * _DOUBLED_CHANNELS + _CHANNELS + channel)] = gm1t * y2t
        grad_radial[(edge, 3 * _DOUBLED_CHANNELS + channel)] = gm3s * y3s + gm5s * y1s
        grad_radial[(edge, 3 * _DOUBLED_CHANNELS + _CHANNELS + channel)] = gm3t * y3t + gm5t * y1t

        gy1s = gm5s * r3s
        gy2s = gm1s * r1s
        gy3s = gm3s * r3s
        gy1t = gm5t * r3t
        gy2t = gm1t * r1t
        gy3t = gm3t * r3t
        # SPDX-SnippetEnd
        dx1s, dx2s, dx3s = _degree_one_transpose_adjoint(
            w11, w12, w13, w21, w22, w23, w31, w32, w33, gy1s, gy2s, gy3s
        )
        dx1t, dx2t, dx3t = _degree_one_transpose_adjoint(
            w11, w12, w13, w21, w22, w23, w31, w32, w33, gy1t, gy2t, gy3t
        )
        source_base = source * (_FULL_ROWS * _CHANNELS) + channel
        target_base = target * (_FULL_ROWS * _CHANNELS) + channel
        cute.arch.atomic_add(
            grad_x.iterator + source_base + _CHANNELS,
            dx1s,
            sem="relaxed",
            scope="gpu",
        )
        cute.arch.atomic_add(
            grad_x.iterator + source_base + 2 * _CHANNELS,
            dx2s,
            sem="relaxed",
            scope="gpu",
        )
        cute.arch.atomic_add(
            grad_x.iterator + source_base + 3 * _CHANNELS,
            dx3s,
            sem="relaxed",
            scope="gpu",
        )
        cute.arch.atomic_add(
            grad_x.iterator + target_base + _CHANNELS,
            dx1t,
            sem="relaxed",
            scope="gpu",
        )
        cute.arch.atomic_add(
            grad_x.iterator + target_base + 2 * _CHANNELS,
            dx2t,
            sem="relaxed",
            scope="gpu",
        )
        cute.arch.atomic_add(
            grad_x.iterator + target_base + 3 * _CHANNELS,
            dx3t,
            sem="relaxed",
            scope="gpu",
        )

        gy_s = (gy1s, gy2s, gy3s)
        gy_t = (gy1t, gy2t, gy3t)
        x_s = (x1s, x2s, x3s)
        x_t = (x1t, x2t, x3t)
        entry = 0
        for row in cutlass.range_constexpr(3):
            for column in cutlass.range_constexpr(3):
                dw[entry] += gy_s[row] * x_s[column] + gy_t[row] * x_t[column]
                entry += 1

    for entry in cutlass.range_constexpr(9):
        _store_warp_sum(grad_wigner, edge, lane, entry + 1, dw[entry])


@cute.jit
def _degree_two(
    gm0: cute.Tensor,
    gm1: cute.Tensor,
    gm2: cute.Tensor,
    wigner: cute.Tensor,
    radial: cute.Tensor,
    x: cute.Tensor,
    grad_x: cute.Tensor,
    grad_wigner: cute.Tensor,
    grad_radial: cute.Tensor,
    edge: cutlass.Int32,
    source: cutlass.Int32,
    target: cutlass.Int32,
    lane: cutlass.Int32,
    *,
    loc: Any = None,
    ip: Any = None,
) -> None:
    weights = cute.make_rmem_tensor((5, 5), cutlass.Float32)
    for row in cutlass.range_constexpr(5):
        for column in cutlass.range_constexpr(5):
            weights[(row, column)] = wigner[(edge, 10 + row * 5 + column)]
    dw = cute.make_rmem_tensor((25,), cutlass.Float32)
    dw.fill(0.0)

    for channel_group in cutlass.range_constexpr(_CHANNELS_PER_LANE):
        channel = lane + channel_group * 32
        xs = cute.make_rmem_tensor((5,), cutlass.Float32)
        xt = cute.make_rmem_tensor((5,), cutlass.Float32)
        for row in cutlass.range_constexpr(5):
            xs[row] = x[(source, 4 + row, channel)]
            xt[row] = x[(target, 4 + row, channel)]

        ys = cute.make_rmem_tensor((5,), cutlass.Float32)
        yt = cute.make_rmem_tensor((5,), cutlass.Float32)
        for row in cutlass.range_constexpr(5):
            ys[row] = weights[(row, 0)] * xs[0]
            yt[row] = weights[(row, 0)] * xt[0]
            for column in cutlass.range_constexpr(1, 5):
                ys[row] += weights[(row, column)] * xs[column]
                yt[row] += weights[(row, column)] * xt[column]

        # SPDX-SnippetBegin
        # SPDX-SnippetCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
        # SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
        # SPDX-License-Identifier: MIT AND Apache-2.0
        # Retained degree-two packed radial-gradient and L-row adjoint mapping.
        gm2s = gm0[(edge, 2 * _DOUBLED_CHANNELS + channel)]
        gm2t = gm0[(edge, 2 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        gm4s = gm1[(edge, 1 * _DOUBLED_CHANNELS + channel)]
        gm4t = gm1[(edge, 1 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        gm6s = gm1[(edge, 3 * _DOUBLED_CHANNELS + channel)]
        gm6t = gm1[(edge, 3 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        gm7s = gm2[(edge, 0 * _DOUBLED_CHANNELS + channel)]
        gm7t = gm2[(edge, 0 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        gm8s = gm2[(edge, 1 * _DOUBLED_CHANNELS + channel)]
        gm8t = gm2[(edge, 1 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        r2s = radial[(edge, 2 * _DOUBLED_CHANNELS + channel)]
        r2t = radial[(edge, 2 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        r4s = radial[(edge, 4 * _DOUBLED_CHANNELS + channel)]
        r4t = radial[(edge, 4 * _DOUBLED_CHANNELS + _CHANNELS + channel)]
        r5s = radial[(edge, 5 * _DOUBLED_CHANNELS + channel)]
        r5t = radial[(edge, 5 * _DOUBLED_CHANNELS + _CHANNELS + channel)]

        grad_radial[(edge, 2 * _DOUBLED_CHANNELS + channel)] = gm2s * ys[2]
        grad_radial[(edge, 2 * _DOUBLED_CHANNELS + _CHANNELS + channel)] = gm2t * yt[2]
        grad_radial[(edge, 4 * _DOUBLED_CHANNELS + channel)] = gm4s * ys[3] + gm6s * ys[1]
        grad_radial[(edge, 4 * _DOUBLED_CHANNELS + _CHANNELS + channel)] = (
            gm4t * yt[3] + gm6t * yt[1]
        )
        grad_radial[(edge, 5 * _DOUBLED_CHANNELS + channel)] = gm7s * ys[4] + gm8s * ys[0]
        grad_radial[(edge, 5 * _DOUBLED_CHANNELS + _CHANNELS + channel)] = (
            gm7t * yt[4] + gm8t * yt[0]
        )

        gy_s = cute.make_rmem_tensor((5,), cutlass.Float32)
        gy_t = cute.make_rmem_tensor((5,), cutlass.Float32)
        gy_s[0] = gm8s * r5s
        gy_s[1] = gm6s * r4s
        gy_s[2] = gm2s * r2s
        gy_s[3] = gm4s * r4s
        gy_s[4] = gm7s * r5s
        gy_t[0] = gm8t * r5t
        gy_t[1] = gm6t * r4t
        gy_t[2] = gm2t * r2t
        gy_t[3] = gm4t * r4t
        gy_t[4] = gm7t * r5t
        # SPDX-SnippetEnd

        source_base = source * (_FULL_ROWS * _CHANNELS) + channel
        target_base = target * (_FULL_ROWS * _CHANNELS) + channel
        for column in cutlass.range_constexpr(5):
            dxs = weights[(0, column)] * gy_s[0]
            dxt = weights[(0, column)] * gy_t[0]
            for row in cutlass.range_constexpr(1, 5):
                dxs += weights[(row, column)] * gy_s[row]
                dxt += weights[(row, column)] * gy_t[row]
            cute.arch.atomic_add(
                grad_x.iterator + source_base + (4 + column) * _CHANNELS,
                dxs,
                sem="relaxed",
                scope="gpu",
            )
            cute.arch.atomic_add(
                grad_x.iterator + target_base + (4 + column) * _CHANNELS,
                dxt,
                sem="relaxed",
                scope="gpu",
            )

        entry = 0
        for row in cutlass.range_constexpr(5):
            for column in cutlass.range_constexpr(5):
                dw[entry] += gy_s[row] * xs[column] + gy_t[row] * xt[column]
                entry += 1

    for entry in cutlass.range_constexpr(25):
        _store_warp_sum(grad_wigner, edge, lane, entry + 10, dw[entry])


class WarpOwnedWignerConv1Backward:
    """Four independent edge warps with degree-local register lifetimes."""

    @cute.jit
    def __call__(
        self,
        mGm0: cute.Tensor,
        mGm1: cute.Tensor,
        mGm2: cute.Tensor,
        mWigner: cute.Tensor,
        mRadial: cute.Tensor,
        mX: cute.Tensor,
        mSourceIndex: cute.Tensor,
        mTargetIndex: cute.Tensor,
        mGradX: cute.Tensor,
        mGradWigner: cute.Tensor,
        mGradRadial: cute.Tensor,
        stream: CUstream,
    ) -> None:
        self.kernel(
            mGm0,
            mGm1,
            mGm2,
            mWigner,
            mRadial,
            mX,
            mSourceIndex,
            mTargetIndex,
            mGradX,
            mGradWigner,
            mGradRadial,
        ).launch(
            grid=[cute.ceil_div(mGm0.shape[0], _WARPS_PER_CTA), 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mGm0: cute.Tensor,
        mGm1: cute.Tensor,
        mGm2: cute.Tensor,
        mWigner: cute.Tensor,
        mRadial: cute.Tensor,
        mX: cute.Tensor,
        mSourceIndex: cute.Tensor,
        mTargetIndex: cute.Tensor,
        mGradX: cute.Tensor,
        mGradWigner: cute.Tensor,
        mGradRadial: cute.Tensor,
    ) -> None:
        block, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        edge = block * _WARPS_PER_CTA + warp
        if edge < mGm0.shape[0]:
            source = mSourceIndex[edge].to(cutlass.Int32)
            target = mTargetIndex[edge].to(cutlass.Int32)
            _degree_zero(
                mGm0,
                mWigner,
                mRadial,
                mX,
                mGradX,
                mGradWigner,
                mGradRadial,
                edge,
                source,
                target,
                lane,
            )
            _degree_one(
                mGm0,
                mGm1,
                mWigner,
                mRadial,
                mX,
                mGradX,
                mGradWigner,
                mGradRadial,
                edge,
                source,
                target,
                lane,
            )
            _degree_two(
                mGm0,
                mGm1,
                mGm2,
                mWigner,
                mRadial,
                mX,
                mGradX,
                mGradWigner,
                mGradRadial,
                edge,
                source,
                target,
                lane,
            )


__all__ = ["WarpOwnedWignerConv1Backward"]
