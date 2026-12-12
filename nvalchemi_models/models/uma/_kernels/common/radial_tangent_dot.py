# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe kernel for the UMA-S first-order distance VJP."""

from __future__ import annotations

from threading import Lock
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from torch import Tensor

from nvalchemi_models._kernels.fastf32.runtime import (
    cached_kernel,
    compile_kernel,
    current_cuda_stream_handle,
    device_capability,
)

_WIDTH = 128
_BRANCH_COUNT = 5
# The H100 water study selected eight warps. Use four warps for SM80.
_WARPS = {(8, 0): 4, (9, 0): 8}
_CACHE: dict[tuple[torch.device, tuple[int, int]], Any] = {}


class _RadialTangentDot:
    """Each warp reduces all branch-channel products for one edge."""

    def __init__(self, warps: int) -> None:
        self.warps = warps

    @cute.jit
    def __call__(
        self,
        grad0: cute.Tensor,
        grad1: cute.Tensor,
        grad2: cute.Tensor,
        grad3: cute.Tensor,
        grad4: cute.Tensor,
        tangent0: cute.Tensor,
        tangent1: cute.Tensor,
        tangent2: cute.Tensor,
        tangent3: cute.Tensor,
        tangent4: cute.Tensor,
        output: cute.Tensor,
        stream: CUstream,
    ) -> None:
        self.radial_tangent_dot_kernel(
            grad0,
            grad1,
            grad2,
            grad3,
            grad4,
            tangent0,
            tangent1,
            tangent2,
            tangent3,
            tangent4,
            output,
        ).launch(
            grid=[cute.ceil_div(output.shape[0], self.warps), 1, 1],
            block=[self.warps * 32, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def radial_tangent_dot_kernel(
        self,
        grad0: cute.Tensor,
        grad1: cute.Tensor,
        grad2: cute.Tensor,
        grad3: cute.Tensor,
        grad4: cute.Tensor,
        tangent0: cute.Tensor,
        tangent1: cute.Tensor,
        tangent2: cute.Tensor,
        tangent3: cute.Tensor,
        tangent4: cute.Tensor,
        output: cute.Tensor,
    ) -> None:
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        row = block * self.warps + thread // 32
        lane = thread % 32
        if row < output.shape[0]:
            # A valid int32 edge row can exceed the int32 matrix offset range.
            matrix_row = cutlass.Int64(row)
            total = cutlass.Float32(0.0)
            for group in cutlass.range_constexpr(_WIDTH // 32):
                column = lane + group * 32
                total += grad0[(matrix_row, column)] * tangent0[(matrix_row, column)]
                total += grad1[(matrix_row, column)] * tangent1[(matrix_row, column)]
                total += grad2[(matrix_row, column)] * tangent2[(matrix_row, column)]
                total += grad3[(matrix_row, column)] * tangent3[(matrix_row, column)]
                total += grad4[(matrix_row, column)] * tangent4[(matrix_row, column)]
            total = cute.arch.warp_reduction_sum(total, threads_in_group=32)
            if lane == 0:
                output[row] = total


@cached_kernel(_CACHE, Lock())
def _get_compiled(key: tuple[torch.device, tuple[int, int]]) -> Any:
    _, (major, minor) = key
    rows = cute.sym_int32()
    matrix = make_fake_tensor(cutlass.Float32, (rows, _WIDTH), (_WIDTH, 1), assumed_align=4)
    output = make_fake_tensor(cutlass.Float32, (rows,), (1,), assumed_align=4)
    return compile_kernel(
        cute.compile,
        _RadialTangentDot(_WARPS[(major, minor)]),
        *((matrix,) * (2 * _BRANCH_COUNT)),
        output,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options=f"--enable-tvm-ffi --gpu-arch sm_{major}{minor}",
    )


def run_radial_tangent_dot(gradients: list[Tensor], tangents: list[Tensor]) -> Tensor:
    """Launch on the operand device and its current Torch stream."""
    if len(gradients) != _BRANCH_COUNT or len(tangents) != _BRANCH_COUNT:
        raise ValueError("UMA radial tangent dot requires five gradients and five tangents")
    reference = gradients[0]
    device, shape = reference.device, reference.shape
    if device.type != "cuda" or reference.ndim != 2 or shape[1] != _WIDTH:
        raise ValueError("UMA radial tangent dot requires [edges, 128] CUDA tensors")
    operands = (*gradients, *tangents)
    for tensor in operands:
        if tensor.device != device or tensor.shape != shape or tensor.dtype != torch.float32:
            raise ValueError("UMA radial tangent dot requires matching FP32 shapes and devices")

    result = reference.new_empty((shape[0],))
    if shape[0] == 0:
        return result
    capability = device_capability(device)
    if capability not in _WARPS:
        raise ValueError(f"UMA radial tangent dot is unavailable for CUDA capability {capability}")
    with torch.cuda.device(device):
        compiled = _get_compiled((device, capability))
        stream = CUstream(current_cuda_stream_handle(device))
        compiled(*(value.contiguous() for value in operands), result, stream)
    return result
