# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 indexed-row BF16x6 direction kernel for MACE FastF32.

One task owns one ``64 x path_width`` destination tile. Its five int32 fields are::

    (sorted_start, valid_rows, output_offset, group_index, input_offset)

``permutation[sorted_start + local_row]`` maps a species-grouped logical row
back to the original feature row. The kernel gathers A through this mapping,
performs one BF16x6 matrix product, and scatters C back through the same
mapping. Every task names a real packed weight group. Input-adjoint blocks with
no contributing path are omitted; the caller zero-initializes their result.

The same entry point runs forward and dX with direction-specific packed
matrices and task tables. Atom and task counts are symbolic and are not part
of the compile key.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32.runtime import (
    cached_kernel,
    compile_kernel,
    current_cuda_stream_handle,
)
from nvalchemi_models._kernels.fastf32.runtime import (
    validate_cuda_tensor as _validate_tensor,
)
from nvalchemi_models._kernels.fastf32.validation import (
    INT32_MAX as _INT32_MAX,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _ALIGNMENT,
)

_TILE_M = 64
_DEFAULT_PATH_WIDTH = 128
_SUPPORTED_PATH_WIDTHS = frozenset({96, _DEFAULT_PATH_WIDTH})
_STAGES = 1
_THREADS = 128
_TASK_COLUMNS = 5
_SUPPORTED_BLOCK_K = frozenset({32, 64})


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
    """Static properties that change generated SM90 code."""

    device_index: int
    architecture: tuple[int, int]
    all_tiles_full: bool
    block_k: int
    group_count: int
    path_width: int
    input_width: int
    output_width: int
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    class _Sm90IndexedBF16x6RsGemm:
        """Direct-grid BF16x6 RS-WGMMA operation for permuted row tiles."""

        def __init__(
            self,
            *,
            all_tiles_full: bool,
            block_k: int,
            group_count: int,
            path_width: int,
            input_width: int,
            output_width: int,
        ) -> None:
            self.all_tiles_full = all_tiles_full
            self.block_k = block_k
            self.group_count = group_count
            self.path_width = path_width
            self.input_width = input_width
            self.output_width = output_width
            self.cta_tiler = (_TILE_M, path_width, block_k)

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
                (self.path_width, self.block_k),
            )

        @cute.jit
        def __call__(
            self,
            mA_root: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mPermutation: cute.Tensor,
            mTasks: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_mma = make_bf16_tiled_mma(_TILE_M, self.path_width)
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
                mA_root,
                tma_b0,
                tma_tensor_b0,
                tma_b1,
                tma_tensor_b1,
                tma_b2,
                tma_tensor_b2,
                mC_root,
                mPermutation,
                mTasks,
                tiled_mma,
                b_layout,
            ).launch(
                grid=[mTasks.shape[0], 1, 1],
                block=[_THREADS, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mA_root: cute.Tensor,
            tma_b0: cute.CopyAtom,
            mB0: cute.Tensor,
            tma_b1: cute.CopyAtom,
            mB1: cute.Tensor,
            tma_b2: cute.CopyAtom,
            mB2: cute.Tensor,
            mC_root: cute.Tensor,
            mPermutation: cute.Tensor,
            mTasks: cute.Tensor,
            tiled_mma: cute.TiledMma,
            b_layout: cute.ComposedLayout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            task_idx, _, _ = cute.arch.block_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            sorted_start = cute.arch.make_warp_uniform(mTasks[(task_idx, 0)])
            if cutlass.const_expr(self.all_tiles_full):
                valid_rows = cutlass.Int32(_TILE_M)
            else:
                valid_rows = cute.arch.make_warp_uniform(mTasks[(task_idx, 1)])
            output_offset = cute.arch.make_warp_uniform(mTasks[(task_idx, 2)])
            group_idx = cute.arch.make_warp_uniform(mTasks[(task_idx, 3)])
            input_offset = cute.arch.make_warp_uniform(mTasks[(task_idx, 4)])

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

            # Build register fragments from a layout-only source template.  The
            # actual values are gathered explicitly through ``mPermutation``.
            a_template = cute.make_tensor(
                mA_root.iterator,
                cute.make_layout(
                    (mA_root.shape[0], self.path_width, 1),
                    stride=(self.input_width, 1, 0),
                ),
            )
            gA_template = cute.local_tile(
                a_template,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgA_template = thr_mma.partition_A(gA_template)
            first_a_tile = tAgA_template[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_a_tile)
            tArA1 = tiled_mma.make_fragment_A(first_a_tile)
            tArA2 = tiled_mma.make_fragment_A(first_a_tile)
            tArA_raw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            num_k_blocks = cute.size(tArA0, mode=[2])

            a_coords = cute.make_identity_tensor(a_template.shape)
            gA_coords = cute.local_tile(
                a_coords,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            tApA = thr_mma.partition_A(gA_coords)

            c_coords = cute.make_identity_tensor((_TILE_M, self.path_width, 1))
            c_coord_tile = cute.local_tile(
                c_coords[None, None, 0],
                self.cta_tiler,
                (0, 0, None),
                proj=(1, 1, None),
            )
            tCpC = thr_mma.partition_C(c_coord_tile)
            accumulators = cute.make_rmem_tensor(tCpC.shape, cutlass.Float32)

            pipeline_init_wait(cluster_shape_mn=(1, 1))
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                _STAGES,
            )
            consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                _STAGES,
            )
            accumulators.fill(0.0)
            tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)

            # Every task owns one real, independent matrix contribution.  The
            # planner omits input-adjoint blocks with no contributing path, so
            # the pipeline has one uniform control-flow path and needs neither
            # atomics nor an in-CTA reduction table.
            tBgB0 = tBgB0_all[(None, 0, None, group_idx)]
            tBgB1 = tBgB1_all[(None, 0, None, group_idx)]
            tBgB2 = tBgB2_all[(None, 0, None, group_idx)]

            for k_tile in cutlass.range_constexpr(self.path_width // self.block_k):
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

                a_coord_tile = tApA[(None, None, None, k_tile)]
                for value_idx in cutlass.range_constexpr(cute.size(tArA_raw)):
                    fragment_coord = cute.idx2crd(value_idx, tArA_raw.shape)
                    source_coord = a_coord_tile[fragment_coord]
                    value = cutlass.Float32(0.0)
                    original_row = cutlass.Int32(0)
                    if cutlass.const_expr(self.all_tiles_full):
                        original_row = mPermutation[sorted_start + source_coord[0]]
                        value = mA_root[
                            original_row,
                            input_offset + source_coord[1],
                            0,
                        ]
                    else:
                        if source_coord[0] < valid_rows:
                            original_row = mPermutation[sorted_start + source_coord[0]]
                            value = mA_root[
                                original_row,
                                input_offset + source_coord[1],
                                0,
                            ]
                    tArA_raw[fragment_coord] = value

                ready = mainloop_pipeline.consumer_try_wait(consumer_state)
                # One BK32 tile contains two disjoint WGMMA K16 slices.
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

            # Complete the final empty mbarrier arrival before the producer
            # warp exits, matching the validated persistent GEMM lifecycle.
            if warp_idx == 0:
                mainloop_pipeline.producer_tail(producer_state)

            accumulators.store(accumulators.load())
            for value_idx in cutlass.range_constexpr(cute.size(accumulators)):
                fragment_coord = cute.idx2crd(value_idx, accumulators.shape)
                destination_coord = tCpC[fragment_coord]
                original_row = cutlass.Int32(0)
                if cutlass.const_expr(self.all_tiles_full):
                    original_row = mPermutation[sorted_start + destination_coord[0]]
                    mC_root[
                        original_row,
                        output_offset + destination_coord[1],
                        0,
                    ] = accumulators[fragment_coord]
                else:
                    if destination_coord[0] < valid_rows:
                        original_row = mPermutation[sorted_start + destination_coord[0]]
                        mC_root[
                            original_row,
                            output_offset + destination_coord[1],
                            0,
                        ] = accumulators[fragment_coord]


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


def _validate_flattened_address_range(rows: int, width: int) -> None:
    if rows > _INT32_MAX // width:
        raise ValueError("source/output flattened address range exceeds int32")


def _compile_key(
    source3: torch.Tensor,
    b0_nkg: torch.Tensor,
    b1_nkg: torch.Tensor,
    b2_nkg: torch.Tensor,
    output3: torch.Tensor,
    permutation: torch.Tensor,
    tasks: torch.Tensor,
    *,
    block_k: int,
    all_tiles_full: bool,
    input_width: int,
    output_width: int,
    path_width: int,
) -> _CompileKey:
    index = source3.device.index
    if index is None:
        index = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(index)
    tensors = (source3, b0_nkg, b1_nkg, b2_nkg, output3, permutation, tasks)
    return _CompileKey(
        device_index=index,
        architecture=(major, minor),
        all_tiles_full=all_tiles_full,
        block_k=block_k,
        group_count=int(b0_nkg.shape[2]),
        path_width=path_width,
        input_width=input_width,
        output_width=output_width,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    dynamic_rows = cute.sym_int32()
    dynamic_tasks = cute.sym_int32()
    fake_a = make_fake_tensor(
        cutlass.Float32,
        (dynamic_rows, key.input_width, 1),
        key.layouts[0],
        assumed_align=_ALIGNMENT,
    )
    fake_b0 = make_fake_tensor(
        cutlass.BFloat16,
        (key.path_width, key.path_width, key.group_count),
        key.layouts[1],
        assumed_align=_ALIGNMENT,
    )
    fake_b1 = make_fake_tensor(
        cutlass.BFloat16,
        (key.path_width, key.path_width, key.group_count),
        key.layouts[2],
        assumed_align=_ALIGNMENT,
    )
    fake_b2 = make_fake_tensor(
        cutlass.BFloat16,
        (key.path_width, key.path_width, key.group_count),
        key.layouts[3],
        assumed_align=_ALIGNMENT,
    )
    fake_c = make_fake_tensor(
        cutlass.Float32,
        (dynamic_rows, key.output_width, 1),
        key.layouts[4],
        assumed_align=_ALIGNMENT,
    )
    fake_permutation = make_fake_tensor(
        cutlass.Int32,
        (dynamic_rows,),
        key.layouts[5],
        assumed_align=4,
    )
    fake_tasks = make_fake_tensor(
        cutlass.Int32,
        (dynamic_tasks, _TASK_COLUMNS),
        key.layouts[6],
        assumed_align=_ALIGNMENT,
    )
    operation = _Sm90IndexedBF16x6RsGemm(
        all_tiles_full=key.all_tiles_full,
        block_k=key.block_k,
        group_count=key.group_count,
        path_width=key.path_width,
        input_width=key.input_width,
        output_width=key.output_width,
    )
    compiled = compile_kernel(
        cute.compile,
        operation,
        fake_a,
        fake_b0,
        fake_b1,
        fake_b2,
        fake_c,
        fake_permutation,
        fake_tasks,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def run_direction(
    source: torch.Tensor,
    weight_big_gnk: torch.Tensor,
    weight_small_gnk: torch.Tensor,
    permutation: torch.Tensor,
    tasks: torch.Tensor,
    *,
    block_k: int,
    output_width: int,
    path_width: int = _DEFAULT_PATH_WIDTH,
    all_tiles_full: bool = False,
    zero_initialize_output: bool = False,
) -> torch.Tensor:
    """Run one indexed BF16x6 forward or input-adjoint launch.

    Parameters
    ----------
        source: Contiguous CUDA FP32 matrix ``[M, input_width]``.
        weight_big_gnk: Leading BF16 plane ``[groups, path_width, path_width]`` in
            direction-specific ``[destination, source]`` matrix order.
        weight_small_gnk: Residual planes ``cat(p1, p2)`` with shape
            ``[2 * groups, path_width, path_width]`` and the same matrix order.
        permutation: Contiguous int32 ``[M]`` mapping sorted positions to
            original source/output rows.
        tasks: Contiguous int32 ``[T, 5]`` rows containing
            ``(sorted_start, valid_rows, output_offset, group, input_offset)``.
        block_k: Static K tile, currently 32 or 64.
        output_width: Width of the allocated FP32 result.
        path_width: Static square matrix width, currently 96 or 128.
        all_tiles_full: Trusted prepared-plan fact that every task owns exactly
            64 rows.  True selects an unpredicated compile-time specialization.
        zero_initialize_output: Allocate a zeroed result before launching the
            GEMM.  Input adjoints use this only when their task table omits
            destination blocks with no contributing path.

    Returns
    -------
        A contiguous CUDA FP32 matrix ``[M, output_width]``.  Exactly one CuTe
        GEMM kernel is launched; an optional allocator memset and compilation
        are outside that count.
    """
    _validate_tensor(source, name="source", dtype=torch.float32, ndim=2)
    _validate_tensor(
        weight_big_gnk,
        name="weight_big_gnk",
        dtype=torch.bfloat16,
        ndim=3,
    )
    _validate_tensor(
        weight_small_gnk,
        name="weight_small_gnk",
        dtype=torch.bfloat16,
        ndim=3,
    )
    _validate_tensor(permutation, name="permutation", dtype=torch.int32, ndim=1)
    _validate_tensor(tasks, name="tasks", dtype=torch.int32, ndim=2)

    if source.requires_grad:
        raise ValueError("the CuTe direction input must be detached from autograd")
    if weight_big_gnk.requires_grad or weight_small_gnk.requires_grad:
        raise ValueError("BF16x6 packed weights must be frozen")
    if isinstance(block_k, bool) or not isinstance(block_k, int):
        raise TypeError("block_k must be an integer")
    if block_k not in _SUPPORTED_BLOCK_K:
        raise ValueError("block_k must be 32 or 64")
    if isinstance(path_width, bool) or not isinstance(path_width, int):
        raise TypeError("path_width must be an integer")
    if path_width not in _SUPPORTED_PATH_WIDTHS:
        raise ValueError("path_width must be 96 or 128")
    if path_width % block_k:
        raise ValueError("block_k must divide path_width")
    if isinstance(output_width, bool) or not isinstance(output_width, int):
        raise TypeError("output_width must be an integer")
    if output_width <= 0 or output_width % path_width:
        raise ValueError("output_width must be a positive multiple of path_width")
    if not isinstance(all_tiles_full, bool):
        raise TypeError("all_tiles_full must be a bool")
    if not isinstance(zero_initialize_output, bool):
        raise TypeError("zero_initialize_output must be a bool")

    rows, input_width = (int(value) for value in source.shape)
    if rows <= 0:
        raise ValueError("source must contain at least one row")
    if input_width <= 0 or input_width % path_width:
        raise ValueError("source width must be a positive multiple of path_width")
    _validate_flattened_address_range(rows, max(input_width, output_width))

    if tuple(weight_big_gnk.shape[1:]) != (path_width, path_width):
        raise ValueError("weight_big_gnk must have shape [groups, path_width, path_width]")
    groups = int(weight_big_gnk.shape[0])
    if groups <= 0:
        raise ValueError("at least one packed weight group is required")
    maximum_packed_groups = _INT32_MAX // (path_width * path_width)
    if groups > maximum_packed_groups:
        raise ValueError("packed group count exceeds the safe int32 address range")
    expected_residual_shape = (2 * groups, path_width, path_width)
    if tuple(weight_small_gnk.shape) != expected_residual_shape:
        raise ValueError(
            f"weight_small_gnk must contain cat(p1, p2) with shape {list(expected_residual_shape)}"
        )
    if tuple(permutation.shape) != (rows,):
        raise ValueError(f"permutation must have shape [{rows}]")
    if int(tasks.shape[0]) <= 0 or tuple(tasks.shape[1:]) != (_TASK_COLUMNS,):
        raise ValueError("tasks must have non-empty shape [task_count, 5]")
    if int(tasks.shape[0]) > _INT32_MAX:
        raise ValueError("task count exceeds the int32 launch range")

    prepared = (weight_big_gnk, weight_small_gnk, permutation, tasks)
    if any(tensor.device != source.device for tensor in prepared):
        raise ValueError("source and all prepared tensors must share a CUDA device")
    for name, tensor, alignment in (
        ("source", source, _ALIGNMENT),
        ("weight_big_gnk", weight_big_gnk, _ALIGNMENT),
        ("weight_small_gnk", weight_small_gnk, _ALIGNMENT),
        ("permutation", permutation, 4),
        ("tasks", tasks, _ALIGNMENT),
    ):
        if tensor.data_ptr() % alignment:
            raise ValueError(f"{name} must be {alignment}-byte aligned")

    reason = _unavailable_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)

    output_factory = torch.zeros if zero_initialize_output else torch.empty
    output = output_factory((rows, output_width), dtype=torch.float32, device=source.device)
    weight_nkg_shape = (path_width, path_width, groups)
    weight_nkg_stride = (
        path_width,
        1,
        path_width * path_width,
    )
    b0_nkg = weight_big_gnk.as_strided(weight_nkg_shape, weight_nkg_stride)
    weight_p1_gnk, weight_p2_gnk = weight_small_gnk.split(groups, dim=0)
    b1_nkg = weight_p1_gnk.as_strided(weight_nkg_shape, weight_nkg_stride)
    b2_nkg = weight_p2_gnk.as_strided(weight_nkg_shape, weight_nkg_stride)
    source3 = source.detach().as_strided(
        (rows, input_width, 1),
        (*source.stride(), 0),
    )
    output3 = output.as_strided(
        (rows, output_width, 1),
        (*output.stride(), 0),
    )
    key = _compile_key(
        source3,
        b0_nkg,
        b1_nkg,
        b2_nkg,
        output3,
        permutation,
        tasks,
        block_k=block_k,
        all_tiles_full=all_tiles_full,
        input_width=input_width,
        output_width=output_width,
        path_width=path_width,
    )

    with torch.cuda.device(source.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(source.device)
        compiled(
            source3,
            b0_nkg,
            b1_nkg,
            b2_nkg,
            output3,
            permutation,
            tasks,
            CUstream(stream),
        )
    return output


__all__ = ["CUTE_AVAILABLE", "run_direction"]
