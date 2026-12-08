# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Stream-ordered admission for the scaled Hopper Conv1 forward."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models.models.uma._kernels.conv1 import CONV1_GEMM_INPUT_WIDTHS
from nvalchemi_models.models.uma._kernels.sm90.conv1.common import CUTE_AVAILABLE, _device_info

if TYPE_CHECKING:
    from collections.abc import Sequence

    from nvalchemi_models._kernels.fastf32.linear.plan import GroupedLinearPath

LIVE_SCALE = 16.0
WEIGHT_SCALE = 256.0
# The midpoint rounds to infinity with round-to-nearest-even FP16 conversion.
LIVE_LIMIT = 65520.0 / LIVE_SCALE

_THREADS = 256
_ELEMENTS_PER_THREAD = 4
_BLOCK_ELEMENTS = _THREADS * _ELEMENTS_PER_THREAD
_SCAN_WIDTHS = (CONV1_GEMM_INPUT_WIDTHS[0], *(w // 2 for w in CONV1_GEMM_INPUT_WIDTHS[1:]))
_LOCK = threading.RLock()
_COMPILED = {}


def prepare_scaled_forward_weights(
    blocks: Sequence[torch.Tensor], paths: tuple[GroupedLinearPath, ...]
) -> torch.Tensor | None:
    """Prepare the FP16 path from canonical weights when the cold split fits."""
    from ._forward_fp16 import prepare_forward_weights

    # Match the wide pack's route-major [route, block, input, output] order
    # and apply coefficients before narrowing, including the Gaussian sums.
    with torch.inference_mode(False):
        width = paths[0].path_width
        weights = torch.stack(
            [
                block.reshape(-1, width, width) * path.coefficient
                for block, path in zip(blocks, paths, strict=True)
            ],
            dim=1,
        ).reshape(-1, width, width)
        scaled = weights.transpose(-2, -1).contiguous() * WEIGHT_SCALE
        high = scaled.to(torch.float16)
        if not bool(torch.isfinite(high).all().item()):
            return None
        low = (scaled - high.float()).to(torch.float16)
        return prepare_forward_weights(high, low)


if CUTE_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Boolean, Float32, Int32, Int64
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    @cute.jit
    def _bad_value(value: Float32):
        in_range = (value > Float32(-LIVE_LIMIT)) & (value < Float32(LIVE_LIMIT))
        return Int32(in_range == Boolean(False))

    @cute.jit
    def _load4(source, offset: Int64):
        elements = cute.make_tensor((source.iterator + offset).align(16), cute.make_layout(4))
        registers = cute.make_rmem_tensor(elements.shape, Float32)
        cute.autovec_copy(elements, registers)
        return registers.load()

    @cute.jit
    def _rejected(
        source,
        cta: Int32,
        ctas: Int32,
        lane: Int32,
        width: cutlass.Constexpr,
        complex_mode: cutlass.Constexpr,
    ):
        stride = Int64(ctas) * _BLOCK_ELEMENTS
        size = Int64(source.shape[0])
        if cutlass.const_expr(complex_mode):
            size = size // 2
        index = Int64(cta) * _BLOCK_ELEMENTS + lane * _ELEMENTS_PER_THREAD
        bad = Int32(0)
        while index < size:
            if cutlass.const_expr(complex_mode):
                # Source rows are [real..., imaginary...]. Use the actual
                # rounded FP32 sum that the Gaussian three-product path splits.
                real_offset = index // width * width + index
                real = _load4(source, real_offset)
                imaginary = _load4(source, real_offset + width)
                for j in cutlass.range_constexpr(_ELEMENTS_PER_THREAD):
                    r, i = real[j], imaginary[j]
                    bad = bad | _bad_value(r) | _bad_value(i) | _bad_value(r + i)
            else:
                values = _load4(source, index)
                for j in cutlass.range_constexpr(_ELEMENTS_PER_THREAD):
                    bad = bad | _bad_value(values[j])
            index += stride
        return bad

    @cute.kernel
    def conv1_forward_eligibility_kernel(
        m0, m1, m2, rejected, ctas0: Int32, ctas1: Int32, ctas2: Int32
    ):
        cta, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        bad = Int32(0)
        if cta < ctas0:
            bad = _rejected(m0, cta, ctas0, thread, _SCAN_WIDTHS[0], False)
        elif cta < ctas0 + ctas1:
            bad = _rejected(m1, cta - ctas0, ctas1, thread, _SCAN_WIDTHS[1], True)
        else:
            bad = _rejected(m2, cta - ctas0 - ctas1, ctas2, thread, _SCAN_WIDTHS[2], True)
        ballot = cute.arch.vote_ballot_sync(bad != 0)
        if ballot != 0 and cute.arch.lane_idx() == 0:
            cute.arch.atomic_or(rejected.iterator, Int32(1), scope="gpu")

    @cute.jit
    def _launch(m0, m1, m2, rejected, ctas0: Int32, ctas1: Int32, ctas2: Int32, stream: CUstream):
        conv1_forward_eligibility_kernel(m0, m1, m2, rejected, ctas0, ctas1, ctas2).launch(
            grid=(ctas0 + ctas1 + ctas2, 1, 1), block=(_THREADS, 1, 1), stream=stream
        )


def conv1_forward_eligibility(m0: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
    """Return a per-invocation GPU flag. Zero permits scaled FP16x3."""
    device_index, architecture, sm_count = _device_info(m0.device)
    rows = m0.shape[0]
    ctas = tuple(
        min(8 * sm_count, max(1, (rows * w + _BLOCK_ELEMENTS - 1) // _BLOCK_ELEMENTS))
        for w in _SCAN_WIDTHS
    )
    with torch.cuda.device(device_index):
        rejected = torch.zeros(1, dtype=torch.int32, device=m0.device)
        tensors = (m0.detach().view(-1), m1.detach().view(-1), m2.detach().view(-1), rejected)
        key = (device_index, architecture)
        fn = _COMPILED.get(key)
        if fn is None:
            with _LOCK:
                fn = _COMPILED.get(key)
                if fn is None:
                    args = tuple(
                        from_dlpack(
                            tensor, assumed_align=16, enable_tvm_ffi=True
                        ).mark_layout_dynamic(leading_dim=0)
                        for tensor in tensors
                    )
                    fn = compile_kernel(
                        cute.compile,
                        _launch,
                        *args,
                        *(Int32(cta) for cta in ctas),
                        make_fake_stream(use_tvm_ffi_env_stream=False),
                        options="--enable-tvm-ffi",
                    )
                    _COMPILED[key] = fn
        stream = CUstream(torch.cuda.current_stream(device_index).cuda_stream)
        fn(*tensors, *ctas, stream)
    return rejected
