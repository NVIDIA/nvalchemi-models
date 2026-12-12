# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-only SM90 proof of one-launch model fusion around shared BF16x6.

This module is deliberately outside the installed ``nvalchemi_models``
package.  It is a small executable specification for downstream model kernels:

1. scale the model input in registers;
2. split those transformed values with the shared BF16x6 decomposition;
3. accumulate with the shared six-product RS-WGMMA operation; and
4. add bias, apply SiLU, and store the final result directly.

The fixed 64 x 128 x 128 shape keeps the proof easy to inspect.  It is not a
second general-purpose linear implementation and is not used by production
dispatch.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32.bf16x6 import pack_bf16x6_weights

_TILE_M = 64
_TILE_N = 128
_TILE_K = 32
_FULL_K = 128
_STAGES = 1
_THREADS = 128
_ALIGNMENT = 16
INPUT_SCALE = 0.75


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.hopper_helpers as sm90_utils
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.memory import SmemAllocator
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.tensor_utils import LayoutEnum

    from nvalchemi_models._kernels.fastf32.bf16x6 import split_fp32_pair
    from nvalchemi_models._kernels.fastf32.sm90 import (
        accumulate_bf16x6_tile,
        make_bf16_tiled_mma,
    )
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _silu(
        value: cutlass.Float32,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> cutlass.Float32:
        """Apply the model-owned SiLU epilogue in the caller's registers."""
        one = cutlass.Float32(1.0)
        sigmoid = one / (one + cute.math.exp(-value, loc=loc, ip=ip))
        return value * sigmoid

    class _Sm90ModelFusedShell:
        """One complete model-style kernel, independent from generic linear."""

        cta_tiler = (_TILE_M, _TILE_N, _TILE_K)

        def _make_tma_atom(
            self,
            tensor: cute.Tensor,
            smem_layout_staged: cute.ComposedLayout,
        ) -> tuple[cute.CopyAtom, cute.Tensor]:
            smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
            return cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
                tensor,
                smem_layout,
                (_TILE_N, _TILE_K),
            )

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mBias: cute.Tensor,
            mOutput: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_mma = make_bf16_tiled_mma(_TILE_M, _TILE_N)
            b_layout = sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR,
                self.cta_tiler,
                cutlass.BFloat16,
                _STAGES,
            )
            tma_b0, tma_tensor_b0 = self._make_tma_atom(mB0, b_layout)
            tma_b1, tma_tensor_b1 = self._make_tma_atom(mB1, b_layout)
            tma_b2, tma_tensor_b2 = self._make_tma_atom(mB2, b_layout)

            @cute.struct
            class SharedStorage:
                pipeline_barriers: cute.struct.MemRange[
                    cutlass.Int64,
                    _STAGES * 2,
                ]
                b0: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]
                b1: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]
                b2: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.BFloat16,
                        cute.cosize(b_layout),
                    ],
                    1024,
                ]

            self.shared_storage = SharedStorage
            kernel = self.kernel(
                mA,
                tma_b0,
                tma_tensor_b0,
                tma_b1,
                tma_tensor_b1,
                tma_b2,
                tma_tensor_b2,
                mBias,
                mOutput,
                tiled_mma,
                b_layout,
            )
            kernel.launch(
                grid=[1, 1, 1],
                block=[_THREADS, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mA: cute.Tensor,
            tma_b0: cute.CopyAtom,
            mB0: cute.Tensor,
            tma_b1: cute.CopyAtom,
            mB1: cute.Tensor,
            tma_b2: cute.CopyAtom,
            mB2: cute.Tensor,
            mBias: cute.Tensor,
            mOutput: cute.Tensor,
            tiled_mma: cute.TiledMma,
            b_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b0)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b1)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b2)

            allocator = SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sB0 = storage.b0.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            sB1 = storage.b1.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            sB2 = storage.b2.get_tensor(b_layout.outer, swizzle=b_layout.inner)

            mainloop_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.pipeline_barriers.data_ptr(),
                num_stages=_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    _THREADS // 32,
                ),
                tx_count=(
                    cute.size_in_bytes(
                        cutlass.BFloat16,
                        cute.slice_(b_layout, (None, None, 0)),
                    )
                    * 3
                ),
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

            thr_mma = tiled_mma.get_slice(tidx)
            tBsB0 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB0))
            tBsB1 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB1))
            tBsB2 = tiled_mma.make_fragment_B(thr_mma.partition_B(sB2))

            gB0_all = cute.local_tile(
                mB0,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            gB1_all = cute.local_tile(
                mB1,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            gB2_all = cute.local_tile(
                mB2,
                cute.slice_(self.cta_tiler, (0, None, None)),
                (None, None, None),
            )
            tBsB0_tma, tBgB0_all = cute.nvgpu.cpasync.tma_partition(
                tma_b0,
                0,
                cute.make_layout(1),
                cute.group_modes(sB0, 0, 2),
                cute.group_modes(gB0_all, 0, 2),
            )
            tBsB1_tma, tBgB1_all = cute.nvgpu.cpasync.tma_partition(
                tma_b1,
                0,
                cute.make_layout(1),
                cute.group_modes(sB1, 0, 2),
                cute.group_modes(gB1_all, 0, 2),
            )
            tBsB2_tma, tBgB2_all = cute.nvgpu.cpasync.tma_partition(
                tma_b2,
                0,
                cute.make_layout(1),
                cute.group_modes(sB2, 0, 2),
                cute.group_modes(gB2_all, 0, 2),
            )
            tBgB0 = tBgB0_all[(None, 0, None, 0)]
            tBgB1 = tBgB1_all[(None, 0, None, 0)]
            tBgB2 = tBgB2_all[(None, 0, None, 0)]

            gA = cute.local_tile(
                mA,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgA = thr_mma.partition_A(gA)
            first_a_tile = tAgA[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA1 = tiled_mma.make_fragment_A(first_a_tile)
            tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            gOutput = cute.local_tile(
                mOutput,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            tCgOutput = thr_mma.partition_C(gOutput)
            output_coords = cute.make_identity_tensor(mOutput.shape)
            gOutputCoords = cute.local_tile(
                output_coords,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            tCpOutput = thr_mma.partition_C(gOutputCoords)
            accumulators = cute.make_rmem_tensor(tCgOutput.shape, cutlass.Float32)
            accumulators.fill(0.0)

            pipeline_init_wait(cluster_shape_mn=(1, 1))
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                _STAGES,
            )
            consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                _STAGES,
            )
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)

            for k_tile in cutlass.range_constexpr(_FULL_K // _TILE_K):
                if warp_idx == 0:
                    mainloop_pipeline.producer_acquire(producer_state)
                    barrier = mainloop_pipeline.producer_get_barrier(producer_state)
                    cute.copy(
                        tma_b0,
                        tBgB0[(None, k_tile)],
                        tBsB0_tma[(None, producer_state.index)],
                        tma_bar_ptr=barrier,
                    )
                    cute.copy(
                        tma_b1,
                        tBgB1[(None, k_tile)],
                        tBsB1_tma[(None, producer_state.index)],
                        tma_bar_ptr=barrier,
                    )
                    cute.copy(
                        tma_b2,
                        tBgB2[(None, k_tile)],
                        tBsB2_tma[(None, producer_state.index)],
                        tma_bar_ptr=barrier,
                    )
                    mainloop_pipeline.producer_commit(producer_state)
                    producer_state.advance()

                # Model-owned prologue: transform each loaded FP32 value in
                # registers.  No transformed [M,K] tensor is materialized.
                a_tile = tAgA[(None, None, None, k_tile)]
                for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                    fragment_coord = cute.idx2crd(value_idx, tArA_raw.shape)
                    tArA_raw[fragment_coord] = a_tile[fragment_coord] * cutlass.Float32(INPUT_SCALE)

                ready = mainloop_pipeline.consumer_try_wait(consumer_state)
                for k_block in cutlass.range_constexpr(num_k_blocks):
                    a_coord = (None, None, k_block)
                    b_coord = (None, None, k_block, consumer_state.index)
                    a_raw_slice = tArA_raw[a_coord]
                    a0_slice = tArA0[a_coord]
                    a1_slice = tArA1[a_coord]
                    a2_slice = tArA2[a_coord]
                    for pair_idx in cutlass.range_constexpr(cute.size(a0_slice) // 2):
                        value_idx0 = pair_idx * 2
                        value_idx1 = value_idx0 + 1
                        fragment_coord0 = cute.idx2crd(value_idx0, a0_slice.shape)
                        fragment_coord1 = cute.idx2crd(value_idx1, a0_slice.shape)
                        p00, p01, p10, p11, p20, p21 = split_fp32_pair(
                            a_raw_slice[fragment_coord0],
                            a_raw_slice[fragment_coord1],
                        )
                        a0_slice[fragment_coord0] = p00
                        a0_slice[fragment_coord1] = p01
                        a1_slice[fragment_coord0] = p10
                        a1_slice[fragment_coord1] = p11
                        a2_slice[fragment_coord0] = p20
                        a2_slice[fragment_coord1] = p21
                    if cutlass.const_expr(k_block == 0):
                        mainloop_pipeline.consumer_wait(consumer_state, ready)
                    cute.nvgpu.warpgroup.fence()
                    accumulate_bf16x6_tile(
                        tiled_mma,
                        accumulators,
                        tArA0[a_coord],
                        tArA1[a_coord],
                        tArA2[a_coord],
                        tBsB0[b_coord],
                        tBsB1[b_coord],
                        tBsB2[b_coord],
                    )
                    cute.nvgpu.warpgroup.commit_group()
                cute.nvgpu.warpgroup.wait_group(0)
                mainloop_pipeline.consumer_release(consumer_state)
                consumer_state.advance()

            # Model-owned epilogue: bias and activation remain in the same
            # accumulator registers, followed by the only full output store.
            accumulators.store(accumulators.load())
            for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                fragment_coord = cute.idx2crd(value_idx, accumulators.shape)
                global_coord = tCpOutput[fragment_coord]
                channel = global_coord[1]
                value = accumulators[fragment_coord] + mBias[channel]
                accumulators[fragment_coord] = _silu(value)
            cute.autovec_copy(accumulators, tCgOutput)

            if warp_idx == 0:
                mainloop_pipeline.producer_tail(producer_state)


def _unavailable_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    if not torch.cuda.is_available():
        return "PyTorch reports that CUDA is unavailable"
    try:
        capability = torch.cuda.get_device_capability(device)
    except Exception as exc:  # pragma: no cover - runtime dependent
        return f"CUDA capability query failed: {type(exc).__name__}: {exc}"
    if capability != (9, 0):
        return (
            f"SM90 WGMMA requires compute capability 9.0, found sm_{capability[0]}{capability[1]}"
        )
    return None


def _validate_matrix(tensor: torch.Tensor, *, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be rank 2")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")


def _compile_key(tensors: tuple[torch.Tensor, ...]) -> _CompileKey:
    device = tensors[0].device
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _get_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        fake_a = make_fake_tensor(
            cutlass.Float32,
            (_TILE_M, _FULL_K, 1),
            key.layouts[0],
            assumed_align=_ALIGNMENT,
        )
        fake_b0 = make_fake_tensor(
            cutlass.BFloat16,
            (_TILE_N, _FULL_K, 1),
            key.layouts[1],
            assumed_align=_ALIGNMENT,
        )
        fake_b1 = make_fake_tensor(
            cutlass.BFloat16,
            (_TILE_N, _FULL_K, 1),
            key.layouts[2],
            assumed_align=_ALIGNMENT,
        )
        fake_b2 = make_fake_tensor(
            cutlass.BFloat16,
            (_TILE_N, _FULL_K, 1),
            key.layouts[3],
            assumed_align=_ALIGNMENT,
        )
        fake_bias = make_fake_tensor(
            cutlass.Float32,
            (_TILE_N,),
            key.layouts[4],
            assumed_align=_ALIGNMENT,
        )
        fake_output = make_fake_tensor(
            cutlass.Float32,
            (_TILE_M, _TILE_N, 1),
            key.layouts[5],
            assumed_align=_ALIGNMENT,
        )
        compiled = cute.compile(
            _Sm90ModelFusedShell(),
            fake_a,
            fake_b0,
            fake_b1,
            fake_b2,
            fake_bias,
            fake_output,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        return compiled


@dataclass(frozen=True, slots=True)
class PreparedFusedShellSM90:
    """Frozen test fixture whose warm ``run_into`` call launches one kernel."""

    weight_big: torch.Tensor
    weight_residuals: torch.Tensor
    bias: torch.Tensor

    def run_into(self, source: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """Write the fused result into preallocated final output storage."""
        _validate_matrix(source, name="source")
        _validate_matrix(output, name="output")
        if tuple(source.shape) != (_TILE_M, _FULL_K):
            raise ValueError(f"source must have shape [{_TILE_M}, {_FULL_K}]")
        if tuple(output.shape) != (_TILE_M, _TILE_N):
            raise ValueError(f"output must have shape [{_TILE_M}, {_TILE_N}]")
        if source.device != self.bias.device or output.device != self.bias.device:
            raise ValueError("source, packed weights, bias, and output must share a device")

        reason = _unavailable_reason(source.device)
        if reason is not None:
            raise RuntimeError(reason)

        b1_gnk, b2_gnk = self.weight_residuals.split(1, dim=0)
        weight_shape = (_TILE_N, _FULL_K, 1)
        weight_stride = (_FULL_K, 1, _TILE_N * _FULL_K)
        b0 = self.weight_big.as_strided(weight_shape, weight_stride)
        b1 = b1_gnk.as_strided(weight_shape, weight_stride)
        b2 = b2_gnk.as_strided(weight_shape, weight_stride)
        source3 = source.as_strided(
            (_TILE_M, _FULL_K, 1),
            (*source.stride(), 0),
        )
        output3 = output.as_strided(
            (_TILE_M, _TILE_N, 1),
            (*output.stride(), 0),
        )
        tensors = (source3, b0, b1, b2, self.bias, output3)
        key = _compile_key(tensors)
        with torch.cuda.device(source.device):
            compiled = _get_compiled(key)
            stream = torch.cuda.current_stream(source.device)
            compiled(*tensors, CUstream(stream.cuda_stream))
        return output

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        """Allocate only the final output, then execute the fused shell."""
        output = torch.empty(
            (_TILE_M, _TILE_N),
            dtype=torch.float32,
            device=source.device,
        )
        return self.run_into(source, output)


def prepare_fused_shell_sm90(
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> PreparedFusedShellSM90:
    """Pack a fixed logical ``[K,N]`` weight for the test-only fused kernel."""
    _validate_matrix(weight, name="weight")
    if tuple(weight.shape) != (_FULL_K, _TILE_N):
        raise ValueError(f"weight must have shape [{_FULL_K}, {_TILE_N}]")
    if weight.requires_grad:
        raise ValueError("weight must be frozen")
    if not isinstance(bias, torch.Tensor):
        raise TypeError("bias must be a torch.Tensor")
    if bias.dtype != torch.float32:
        raise TypeError("bias must have dtype torch.float32")
    if not bias.is_cuda or bias.device != weight.device:
        raise ValueError("bias and weight must share a CUDA device")
    if bias.ndim != 1 or tuple(bias.shape) != (_TILE_N,):
        raise ValueError(f"bias must have shape [{_TILE_N}]")
    if bias.requires_grad:
        raise ValueError("bias must be frozen")

    with torch.inference_mode(False):
        # WGMMA consumes [destination, source], so transpose the canonical
        # model weight once, outside the timed/captured kernel call.
        packed = pack_bf16x6_weights(
            weight.transpose(0, 1).contiguous().unsqueeze(0),
            name="fused-shell weight",
        )
        packed_bias = bias.contiguous().clone()
    return PreparedFusedShellSM90(
        weight_big=packed.leading,
        weight_residuals=packed.residuals,
        bias=packed_bias,
    )


__all__ = (
    "CUTE_AVAILABLE",
    "INPUT_SCALE",
    "PreparedFusedShellSM90",
    "prepare_fused_shell_sm90",
)
