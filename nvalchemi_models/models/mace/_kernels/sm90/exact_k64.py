# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact-K64 BF16x6 radial projection kernels for qualified MACE shapes on SM90.

The established shared FastF32 linear operation owns 128-by-128 paths.  Its
``block_k=64`` specialization still visits two K tiles and therefore requires
MACE's 64-wide radial activation to be padded.  This file deliberately leaves
that production contract unchanged and supplies one small rectangular engine
for qualified 64-wide MACE radial projections.

Both directions expand the shared BF16x6 decomposition and six-product MMA
functions inside their generated kernel:

* forward: ``[M, 64] @ [64, N] -> [M, N]`` with BM64 x BN128 x BK64;
* input dX: ``[M, N] @ [N, 64] -> [M, 64]`` with BM64 x BN64 x BK64.

Every qualified ``N`` is an exact multiple of both output tile widths.

Weights arrive pre-split into three contiguous BF16 planes in WGMMA-B order
``[destination, reduction]``.  Activations and outputs remain FP32.  There is
no FP32 GEMM fallback, weight gradient, bias, padding, or extraction kernel.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Literal

import torch

from nvalchemi_models._kernels.fastf32.runtime import (
    cached_kernel,
    compile_kernel,
    current_cuda_stream_handle,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _ALIGNMENT,
)
from nvalchemi_models._kernels.fastf32.validation import (
    cuda_autocast_enabled,
)
from nvalchemi_models.models.mace._kernels.radial.exact_k64 import shapes
from nvalchemi_models.models.mace._kernels.radial.exact_k64._launch import (
    _as_rank3,
    _validate_activation,
    _validate_flattened_range,
    _validate_planes,
)

BACKEND = "mace_bf16x6_exact_k64_rs_wgmma_sm90"

_TILE_M = 64
_FORWARD_TILE_N = 128
_DX_TILE_N = 64
_BLOCK_K = 64
_STAGES = 1
_THREADS = 128

_Direction = Literal["forward", "dx"]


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
except Exception as exc:  # pragma: no cover - optional H100 dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    """All static choices that affect one compiled TVM-FFI artifact."""

    direction: _Direction
    device_index: int
    architecture: tuple[int, int]
    predicated_rows: bool
    input_width: int
    output_width: int
    tile_n: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    class _Sm90ExactK64BF16x6:
        """One-stage rectangular RS-A/TMA-B BF16x6 GEMM."""

        def __init__(
            self,
            *,
            predicated_rows: bool,
            input_width: int,
            output_width: int,
            tile_n: int,
        ) -> None:
            self.predicated_rows = predicated_rows
            self.input_width = input_width
            self.output_width = output_width
            self.tile_n = tile_n
            self.cta_tiler = (_TILE_M, tile_n, _BLOCK_K)
            self.k_tile_count = input_width // _BLOCK_K
            self.output_tile_count = output_width // tile_n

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
                (self.tile_n, _BLOCK_K),
            )

        @cute.jit
        def __call__(
            self,
            mA: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_mma = make_bf16_tiled_mma(_TILE_M, self.tile_n)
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
            self.kernel(
                mA,
                tma_b0,
                tma_tensor_b0,
                tma_b1,
                tma_tensor_b1,
                tma_b2,
                tma_tensor_b2,
                mC,
                tiled_mma,
                b_layout,
            ).launch(
                grid=(
                    self.output_tile_count,
                    cute.ceil_div(mC.shape[0], _TILE_M),
                    1,
                ),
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
            mC: cute.Tensor,
            tiled_mma: cute.TiledMma,
            b_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            output_tile, row_tile, _ = cute.arch.block_idx()
            output_tile = cute.arch.make_warp_uniform(output_tile)
            row_tile = cute.arch.make_warp_uniform(row_tile)
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == 0:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b0)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b1)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_b2)

            allocator = SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sB0 = storage.b0.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            sB1 = storage.b1.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )
            sB2 = storage.b2.get_tensor(
                b_layout.outer,
                swizzle=b_layout.inner,
            )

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
            tBgB0 = tBgB0_all[(None, output_tile, None, 0)]
            tBgB1 = tBgB1_all[(None, output_tile, None, 0)]
            tBgB2 = tBgB2_all[(None, output_tile, None, 0)]

            gA = cute.local_tile(
                mA,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgA = thr_mma.partition_A(gA)
            first_a_tile = tAgA[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA1 = tiled_mma.make_fragment_A(first_a_tile)
            tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            gC = cute.local_tile(
                mC,
                self.cta_tiler,
                (row_tile, output_tile, None, 0),
                proj=(1, 1, None),
            )
            tCgC = thr_mma.partition_C(gC)
            accumulators = cute.make_rmem_tensor(tCgC.shape, cutlass.Float32)

            if cutlass.const_expr(self.predicated_rows):
                a_coords = cute.make_identity_tensor(mA.shape)
                gA_coords = cute.local_tile(
                    a_coords,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tApA = thr_mma.partition_A(gA_coords)
                c_coords = cute.make_identity_tensor(mC.shape)
                gC_coords = cute.local_tile(
                    c_coords,
                    self.cta_tiler,
                    (row_tile, output_tile, None, 0),
                    proj=(1, 1, None),
                )
                tCpC = thr_mma.partition_C(gC_coords)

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
            accumulators.fill(0.0)
            input_row_tiles = cute.ceil_div(mA.shape[0], _TILE_M)
            output_row_tiles = cute.ceil_div(mC.shape[0], _TILE_M)

            for k_tile in cutlass.range_constexpr(self.k_tile_count):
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

                if cutlass.const_expr(self.predicated_rows):
                    if row_tile >= input_row_tiles - 1:
                        tArA_raw.fill(0.0)
                        a_tile = tAgA[(None, None, None, k_tile)]
                        a_coord_tile = tApA[(None, None, None, k_tile)]
                        for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                            fragment_coord = cute.idx2crd(
                                value_idx,
                                tArA_raw.shape,
                            )
                            global_coord = a_coord_tile[fragment_coord]
                            if global_coord[0] < mA.shape[0]:
                                tArA_raw[fragment_coord] = a_tile[fragment_coord]
                    else:
                        tArA_raw.store(tAgA[(None, None, None, k_tile)].load())
                else:
                    tArA_raw.store(tAgA[(None, None, None, k_tile)].load())

                ready = mainloop_pipeline.consumer_try_wait(consumer_state)
                for k_block in cutlass.range_constexpr(num_k_blocks):
                    a_coord = (None, None, k_block)
                    b_coord = (
                        None,
                        None,
                        k_block,
                        consumer_state.index,
                    )
                    a_raw_slice = tArA_raw[a_coord]
                    a0_slice = tArA0[a_coord]
                    a1_slice = tArA1[a_coord]
                    a2_slice = tArA2[a_coord]
                    for pair_idx in cutlass.range_constexpr(cute.size(a0_slice) // 2):
                        value_idx0 = pair_idx * 2
                        value_idx1 = value_idx0 + 1
                        fragment_coord0 = cute.idx2crd(
                            value_idx0,
                            a0_slice.shape,
                        )
                        fragment_coord1 = cute.idx2crd(
                            value_idx1,
                            a0_slice.shape,
                        )
                        (
                            p00,
                            p01,
                            p10,
                            p11,
                            p20,
                            p21,
                        ) = split_fp32_pair(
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
                        mainloop_pipeline.consumer_wait(
                            consumer_state,
                            ready,
                        )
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

            accumulators.store(accumulators.load())
            if cutlass.const_expr(self.predicated_rows):
                if row_tile == output_row_tiles - 1:
                    for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                        fragment_coord = cute.idx2crd(
                            value_idx,
                            accumulators.shape,
                        )
                        global_coord = tCpC[fragment_coord]
                        if global_coord[0] < mC.shape[0]:
                            tCgC[fragment_coord] = accumulators[fragment_coord]
                else:
                    cute.autovec_copy(accumulators, tCgC)
            else:
                cute.autovec_copy(accumulators, tCgC)

            if warp_idx == 0:
                mainloop_pipeline.producer_tail(producer_state)


def _unavailable_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - import-failure invariant
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    if not torch.cuda.is_available():
        return "PyTorch reports that CUDA is unavailable"
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception as exc:  # pragma: no cover - runtime dependent
        return f"CUDA capability query failed: {type(exc).__name__}: {exc}"
    if (major, minor) != (9, 0):
        return f"SM90 WGMMA requires compute capability 9.0, found sm_{major}{minor}"
    return None


def _compile_key(
    direction: _Direction,
    source3: torch.Tensor,
    planes3: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output3: torch.Tensor,
    *,
    tile_n: int,
) -> _CompileKey:
    index = source3.device.index
    if index is None:
        index = torch.cuda.current_device()
    tensors = (source3, *planes3, output3)
    return _CompileKey(
        direction=direction,
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        # M is symbolic inside the generated kernel. Always retain the final
        # tile guards so one artifact handles every positive row count.
        predicated_rows=True,
        input_width=int(source3.shape[1]),
        output_width=int(output3.shape[1]),
        tile_n=tile_n,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    dynamic_input_rows = cute.sym_int32()
    dynamic_output_rows = cute.sym_int32()
    fake_a = make_fake_tensor(
        cutlass.Float32,
        (dynamic_input_rows, key.input_width, 1),
        key.layouts[0],
        assumed_align=_ALIGNMENT,
    )
    fake_planes = tuple(
        make_fake_tensor(
            cutlass.BFloat16,
            (key.output_width, key.input_width, 1),
            layout,
            assumed_align=_ALIGNMENT,
        )
        for layout in key.layouts[1:4]
    )
    fake_c = make_fake_tensor(
        cutlass.Float32,
        (dynamic_output_rows, key.output_width, 1),
        key.layouts[4],
        assumed_align=_ALIGNMENT,
    )
    operation = _Sm90ExactK64BF16x6(
        predicated_rows=key.predicated_rows,
        input_width=key.input_width,
        output_width=key.output_width,
        tile_n=key.tile_n,
    )
    compiled = compile_kernel(
        cute.compile,
        operation,
        fake_a,
        *fake_planes,
        fake_c,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def _run(
    direction: _Direction,
    source: torch.Tensor,
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    input_width: int,
    output_width: int,
    tile_n: int,
) -> torch.Tensor:
    if cuda_autocast_enabled():
        raise RuntimeError("CUDA autocast must be disabled for exact-K64 BF16x6")
    rows = _validate_activation(source, name=direction, width=input_width)
    _validate_planes(
        planes,
        shape=(output_width, input_width),
        device=source.device,
    )
    _validate_flattened_range(rows, input_width, output_width)
    reason = _unavailable_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)

    output = torch.empty(
        (rows, output_width),
        dtype=torch.float32,
        device=source.device,
    )
    source3 = _as_rank3(source.detach())
    planes3 = tuple(_as_rank3(plane) for plane in planes)
    output3 = _as_rank3(output)
    key = _compile_key(
        direction,
        source3,
        planes3,
        output3,
        tile_n=tile_n,
    )

    with torch.cuda.device(source.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(source.device)
        compiled(
            source3,
            *planes3,
            output3,
            CUstream(stream),
        )
    return output


def run_forward(
    source: torch.Tensor,
    weight_p0: torch.Tensor,
    weight_p1: torch.Tensor,
    weight_p2: torch.Tensor,
) -> torch.Tensor:
    """Run exact ``[M,64] @ [64,N]`` BF16x6 on the current CUDA stream.

    Each packed plane has shape ``[N,64]`` and stores the corresponding BF16
    residual band of the transposed effective weight. ``N`` is a qualified
    exact multiple of 128.
    The returned tensor is contiguous FP32 ``[M,N]``.
    """
    if not isinstance(weight_p0, torch.Tensor):
        raise TypeError("weight_p0 must be a torch.Tensor")
    if weight_p0.ndim != 2:
        raise ValueError("weight_p0 must have shape [output_width, 64]")
    output_width = int(weight_p0.shape[0])
    if output_width not in shapes.SUPPORTED_OUTPUT_WIDTHS:
        choices = ", ".join(str(width) for width in sorted(shapes.SUPPORTED_OUTPUT_WIDTHS))
        raise ValueError(f"forward output width must be one of: {choices}")
    return _run(
        "forward",
        source,
        (weight_p0, weight_p1, weight_p2),
        input_width=shapes.INPUT_WIDTH,
        output_width=output_width,
        tile_n=_FORWARD_TILE_N,
    )


def run_dx(
    grad_output: torch.Tensor,
    weight_p0: torch.Tensor,
    weight_p1: torch.Tensor,
    weight_p2: torch.Tensor,
) -> torch.Tensor:
    """Run exact ``[M,N] @ [N,64]`` BF16x6 dX on the current CUDA stream.

    Each packed plane has shape ``[64,N]`` and stores one BF16 residual band
    of the effective forward weight. ``N`` is a qualified exact multiple of 64.
    The returned tensor is contiguous FP32 ``[M,64]``; no padded 128-column
    result is produced.
    """
    if not isinstance(grad_output, torch.Tensor):
        raise TypeError("grad_output must be a torch.Tensor")
    if grad_output.ndim != 2:
        raise ValueError("grad_output must have shape [rows, output_width]")
    input_width = int(grad_output.shape[1])
    if input_width not in shapes.SUPPORTED_OUTPUT_WIDTHS:
        choices = ", ".join(str(width) for width in sorted(shapes.SUPPORTED_OUTPUT_WIDTHS))
        raise ValueError(f"dX input width must be one of: {choices}")
    return _run(
        "dx",
        grad_output,
        (weight_p0, weight_p1, weight_p2),
        input_width=input_width,
        output_width=shapes.INPUT_WIDTH,
        tile_n=_DX_TILE_N,
    )


__all__ = (
    "BACKEND",
    "CUTE_AVAILABLE",
    "run_dx",
    "run_forward",
)
