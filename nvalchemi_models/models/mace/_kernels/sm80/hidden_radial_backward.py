# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-launch hidden radial-chain dX kernel for SM80.

The input is the FP32 ``[P,64]`` gradient produced by the separately launched,
already-qualified exact-K64 dX kernel.  This kernel walks the three hidden
layers in reverse, multiplies each saved normalized-SiLU derivative in FP32,
and evaluates ``64 -> 64 -> 64 -> 10`` with BF16x6 HMMA.  The two internal
``[P,64]`` gradient boundaries remain in shared memory.

Packed direction-specific BF16 weights move through a two-stage ``cp.async``
ring.  ``P`` is symbolic and all row-tail accesses are predicated, so changing
the row count does not create another compiled artifact or require padding.

The input is produced by the separately launched, architecture-tuned exact-K64
dX operation.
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
from nvalchemi_models._kernels.fastf32.validation import (
    INT32_MAX as _INT32_MAX,
)
from nvalchemi_models._kernels.fastf32.validation import (
    TENSOR_ALIGNMENT as _ALIGNMENT,
)
from nvalchemi_models._kernels.fastf32.validation import (
    cuda_autocast_enabled,
)

BACKEND = "mace_hidden_radial_chain_dx_bf16x6_hmma_cpasync_sm80"

_TILE_M = 64
_TILE_N = 64
_BLOCK_K = 32
_STAGES = 2
_THREADS = 128
_RADIAL_INPUT_WIDTH = 10
_HIDDEN_WIDTH = 64
_HIDDEN_LAYERS = 3


try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from cutlass.memory import SmemAllocator

    from nvalchemi_models._kernels.fastf32.bf16x6 import split_fp32_pair
    from nvalchemi_models._kernels.fastf32.sm80 import (
        accumulate_bf16x6_tile,
        make_bf16_smem_layout_b,
        make_bf16_tiled_mma,
    )
except Exception as exc:  # pragma: no cover - optional A100 dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None


@dataclass(frozen=True, slots=True)
class _CompileKey:
    """Static layouts defining one symbolic-row SM80 artifact."""

    device_index: int
    architecture: tuple[int, int]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _split_fragment(
        raw: cute.Tensor,
        big: cute.Tensor,
        small: cute.Tensor,
        tiny: cute.Tensor,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Preserve the qualified adjacent-pair RNE BF16x6 split order."""
        for pair_idx in range(cute.size(big) // 2):
            index0 = pair_idx * 2
            index1 = index0 + 1
            coord0 = cute.idx2crd(index0, big.shape, loc=loc, ip=ip)
            coord1 = cute.idx2crd(index1, big.shape, loc=loc, ip=ip)
            p00, p01, p10, p11, p20, p21 = split_fp32_pair(
                raw[coord0],
                raw[coord1],
                loc=loc,
                ip=ip,
            )
            big[coord0] = p00
            big[coord1] = p01
            small[coord0] = p10
            small[coord1] = p11
            tiny[coord0] = p20
            tiny[coord1] = p21

    class _Sm80HiddenRadialDxBF16x6:
        """BM64/BN64/BK32 hidden adjoint with a two-stage cp.async ring."""

        def __init__(self) -> None:
            self.cta_tiler = (_TILE_M, _TILE_N, _BLOCK_K)
            self.k_tile_count = _HIDDEN_WIDTH // _BLOCK_K

        def _make_smem_layout_b(self) -> tuple[cute.Layout, cute.Swizzle]:
            return make_bf16_smem_layout_b(_TILE_N, _BLOCK_K, _STAGES)

        def _make_gmem_tiled_copy_b(self) -> cute.TiledCopy:
            copy_bits = 128
            copy_elements = copy_bits // cutlass.BFloat16.width
            k_vectors = _BLOCK_K // copy_elements
            copy_atom = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
                cutlass.BFloat16,
                num_bits_per_copy=copy_bits,
            )
            thread_layout = cute.make_layout(
                (_THREADS // k_vectors, k_vectors),
                stride=(k_vectors, 1),
            )
            value_layout = cute.make_layout((1, copy_elements))
            return cute.make_tiled_copy_tv(copy_atom, thread_layout, value_layout)

        @cute.jit
        def __call__(
            self,
            mGradHidden: cute.Tensor,
            mDerivative: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mGradInput: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_mma = make_bf16_tiled_mma()
            b_layout, b_swizzle = self._make_smem_layout_b()
            tiled_copy_b = self._make_gmem_tiled_copy_b()
            ldmatrix_atom = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4),
                cutlass.BFloat16,
            )
            tiled_copy_s2r_b = cute.make_tiled_copy_B(ldmatrix_atom, tiled_mma)
            scratch_layout = cute.make_layout(
                (_TILE_M, _HIDDEN_WIDTH, 1),
                stride=(_HIDDEN_WIDTH, 1, 0),
            )

            @cute.struct
            class SharedStorage:
                scratch: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float32,
                        cute.cosize(scratch_layout),
                    ],
                    16,
                ]
                b0: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_layout)],
                    16,
                ]
                b1: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_layout)],
                    16,
                ]
                b2: cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_layout)],
                    16,
                ]

            self.shared_storage = SharedStorage
            self.kernel(
                mGradHidden,
                mDerivative,
                mB0,
                mB1,
                mB2,
                mGradInput,
                tiled_mma,
                tiled_copy_b,
                tiled_copy_s2r_b,
                b_layout,
                b_swizzle,
                scratch_layout,
            ).launch(
                grid=(cute.ceil_div(mGradHidden.shape[0], _TILE_M), 1, 1),
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mGradHidden: cute.Tensor,
            mDerivative: cute.Tensor,
            mB0: cute.Tensor,
            mB1: cute.Tensor,
            mB2: cute.Tensor,
            mGradInput: cute.Tensor,
            tiled_mma: cute.TiledMma,
            tiled_copy_b: cute.TiledCopy,
            tiled_copy_s2r_b: cute.TiledCopy,
            b_layout: cute.Layout,
            b_swizzle: cute.Swizzle,
            scratch_layout: cute.Layout,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            row_tile, _, _ = cute.arch.block_idx()
            row_tile = cute.arch.make_warp_uniform(row_tile)

            allocator = SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sScratch = storage.scratch.get_tensor(scratch_layout)
            sB0 = storage.b0.get_tensor(b_layout, swizzle=b_swizzle)
            sB1 = storage.b1.get_tensor(b_layout, swizzle=b_swizzle)
            sB2 = storage.b2.get_tensor(b_layout, swizzle=b_swizzle)

            thr_mma = tiled_mma.get_slice(tidx)
            thr_copy_b = tiled_copy_b.get_slice(tidx)
            thr_copy_s2r_b = tiled_copy_s2r_b.get_slice(tidx)

            tCsB0 = thr_mma.partition_B(sB0)
            tCsB1 = thr_mma.partition_B(sB1)
            tCsB2 = thr_mma.partition_B(sB2)
            tCrB0 = tiled_mma.make_fragment_B(tCsB0[None, None, None, 0])
            tCrB1 = tiled_mma.make_fragment_B(tCsB1[None, None, None, 0])
            tCrB2 = tiled_mma.make_fragment_B(tCsB2[None, None, None, 0])
            tCsB0Copy = thr_copy_s2r_b.partition_S(sB0)
            tCsB1Copy = thr_copy_s2r_b.partition_S(sB1)
            tCsB2Copy = thr_copy_s2r_b.partition_S(sB2)
            tCrB0Copy = thr_copy_s2r_b.retile(tCrB0)
            tCrB1Copy = thr_copy_s2r_b.retile(tCrB1)
            tCrB2Copy = thr_copy_s2r_b.retile(tCrB2)
            tBsB0 = thr_copy_b.partition_D(sB0)
            tBsB1 = thr_copy_b.partition_D(sB1)
            tBsB2 = thr_copy_b.partition_D(sB2)

            gGradHidden = cute.local_tile(
                mGradHidden,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, None, 1),
            )
            tAgGradHidden = thr_mma.partition_A(gGradHidden)

            scratch_a = cute.local_tile(
                sScratch,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, None, 1),
            )
            scratch_c = cute.local_tile(
                sScratch,
                self.cta_tiler,
                (0, 0, None, 0),
                proj=(1, 1, None),
            )
            tAsScratch = thr_mma.partition_A(scratch_a)
            tCsScratch = thr_mma.partition_C(scratch_c)
            first_a = tAgGradHidden[(None, None, None, 0)]
            tArA0 = tiled_mma.make_fragment_A(first_a)
            tArA1 = tiled_mma.make_fragment_A(first_a)
            tArA2 = tiled_mma.make_fragment_A(first_a)
            tArRaw = cute.make_rmem_tensor_like(tArA0, cutlass.Float32)
            k_blocks = cute.size(tArA0, mode=[2])
            accum = tiled_mma.make_fragment_C(tCsScratch)

            # A physical N64 view lets the last hidden dX share one HMMA shape;
            # only the real first ten coordinates are stored.
            grad_input_view = cute.make_tensor(
                mGradInput.iterator,
                cute.make_layout(
                    (mGradInput.shape[0], _HIDDEN_WIDTH, 1),
                    stride=(_RADIAL_INPUT_WIDTH, 1, 0),
                ),
            )
            gGradInput = cute.local_tile(
                grad_input_view,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, 1, None),
            )
            tCgGradInput = thr_mma.partition_C(gGradInput)
            grad_input_coords = cute.make_identity_tensor(grad_input_view.shape)
            gGradInputCoords = cute.local_tile(
                grad_input_coords,
                self.cta_tiler,
                (row_tile, 0, None, 0),
                proj=(1, 1, None),
            )
            tCpGradInput = thr_mma.partition_C(gGradInputCoords)

            weight_root_layout = cute.make_layout(
                (_HIDDEN_WIDTH, _HIDDEN_WIDTH),
                stride=(_HIDDEN_WIDTH, 1),
            )

            for chain_step in cutlass.range_constexpr(_HIDDEN_LAYERS):
                layer = _HIDDEN_LAYERS - 1 - chain_step
                derivative_view = cute.make_tensor(
                    mDerivative.iterator + layer * _HIDDEN_WIDTH,
                    cute.make_layout(
                        (mDerivative.shape[0], _HIDDEN_WIDTH, 1),
                        stride=(_HIDDEN_LAYERS * _HIDDEN_WIDTH, 1, 0),
                    ),
                )
                gDerivative = cute.local_tile(
                    derivative_view,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tAgDerivative = thr_mma.partition_A(gDerivative)
                derivative_coords = cute.make_identity_tensor(derivative_view.shape)
                gDerivativeCoords = cute.local_tile(
                    derivative_coords,
                    self.cta_tiler,
                    (row_tile, 0, None, 0),
                    proj=(1, None, 1),
                )
                tApDerivative = thr_mma.partition_A(gDerivativeCoords)

                weight_offset = cute.assume(
                    layer * _HIDDEN_WIDTH * _HIDDEN_WIDTH,
                    divby=8,
                )
                b0_view = cute.make_tensor(
                    mB0.iterator + weight_offset,
                    weight_root_layout,
                )
                b1_view = cute.make_tensor(
                    mB1.iterator + weight_offset,
                    weight_root_layout,
                )
                b2_view = cute.make_tensor(
                    mB2.iterator + weight_offset,
                    weight_root_layout,
                )
                gB0 = cute.local_tile(
                    b0_view,
                    self.cta_tiler,
                    (0, 0, None),
                    proj=(None, 1, 1),
                )
                gB1 = cute.local_tile(
                    b1_view,
                    self.cta_tiler,
                    (0, 0, None),
                    proj=(None, 1, 1),
                )
                gB2 = cute.local_tile(
                    b2_view,
                    self.cta_tiler,
                    (0, 0, None),
                    proj=(None, 1, 1),
                )
                tBgB0 = thr_copy_b.partition_S(gB0)
                tBgB1 = thr_copy_b.partition_S(gB1)
                tBgB2 = thr_copy_b.partition_S(gB2)

                cute.copy(
                    tiled_copy_b,
                    tBgB0[None, None, None, 0],
                    tBsB0[None, None, None, 0],
                )
                cute.copy(
                    tiled_copy_b,
                    tBgB1[None, None, None, 0],
                    tBsB1[None, None, None, 0],
                )
                cute.copy(
                    tiled_copy_b,
                    tBgB2[None, None, None, 0],
                    tBsB2[None, None, None, 0],
                )
                cute.arch.cp_async_commit_group()

                accum.fill(0.0)
                for k_tile in cutlass.range_constexpr(2):
                    if cutlass.const_expr(chain_step == 0):
                        raw_source = tAgGradHidden[(None, None, None, k_tile)]
                    else:
                        raw_source = tAsScratch[(None, None, None, k_tile)]
                    derivative_tile = tAgDerivative[(None, None, None, k_tile)]
                    derivative_coord_tile = tApDerivative[(None, None, None, k_tile)]
                    tArRaw.fill(0.0)
                    for value_idx in cutlass.range_constexpr(cute.size(tArRaw)):
                        coord = cute.idx2crd(value_idx, tArRaw.shape)
                        global_coord = derivative_coord_tile[coord]
                        if global_coord[0] < mGradHidden.shape[0]:
                            tArRaw[coord] = raw_source[coord] * derivative_tile[coord]

                    for k_block in cutlass.range_constexpr(k_blocks):
                        a_coord = (None, None, k_block)
                        _split_fragment(
                            tArRaw[a_coord],
                            tArA0[a_coord],
                            tArA1[a_coord],
                            tArA2[a_coord],
                        )

                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    read_stage = k_tile % _STAGES
                    for k_block in cutlass.range_constexpr(k_blocks):
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB0Copy[None, None, k_block, read_stage],
                            tCrB0Copy[None, None, k_block],
                        )
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB1Copy[None, None, k_block, read_stage],
                            tCrB1Copy[None, None, k_block],
                        )
                        cute.copy(
                            tiled_copy_s2r_b,
                            tCsB2Copy[None, None, k_block, read_stage],
                            tCrB2Copy[None, None, k_block],
                        )
                    cute.arch.sync_threads()

                    if cutlass.const_expr(k_tile == 0):
                        cute.copy(
                            tiled_copy_b,
                            tBgB0[None, None, None, 1],
                            tBsB0[None, None, None, 1],
                        )
                        cute.copy(
                            tiled_copy_b,
                            tBgB1[None, None, None, 1],
                            tBsB1[None, None, None, 1],
                        )
                        cute.copy(
                            tiled_copy_b,
                            tBgB2[None, None, None, 1],
                            tBsB2[None, None, None, 1],
                        )
                        cute.arch.cp_async_commit_group()

                    for k_block in cutlass.range_constexpr(k_blocks):
                        a_coord = (None, None, k_block)
                        accumulate_bf16x6_tile(
                            tiled_mma,
                            accum,
                            tArA0[a_coord],
                            tArA1[a_coord],
                            tArA2[a_coord],
                            tCrB0[None, None, k_block],
                            tCrB1[None, None, k_block],
                            tCrB2[None, None, k_block],
                        )

                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                accum.store(accum.load())
                if cutlass.const_expr(chain_step < _HIDDEN_LAYERS - 1):
                    cute.autovec_copy(accum, tCsScratch)
                    cute.arch.sync_threads()
                else:
                    for value_idx in cutlass.range_constexpr(cute.size(accum)):
                        coord = cute.idx2crd(value_idx, accum.shape)
                        global_coord = tCpGradInput[coord]
                        if global_coord[0] < mGradInput.shape[0]:
                            if global_coord[1] < _RADIAL_INPUT_WIDTH:
                                tCgGradInput[coord] = accum[coord]


def _unavailable_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - import-failure invariant
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    if not torch.cuda.is_available():
        return "PyTorch reports that CUDA is unavailable"
    try:
        capability = torch.cuda.get_device_capability(device)
    except Exception as exc:  # pragma: no cover - runtime dependent
        return f"CUDA capability query failed: {type(exc).__name__}: {exc}"
    if capability != (8, 0):
        observed = f"sm_{capability[0]}{capability[1]}"
        return f"SM80 HMMA requires compute capability 8.0, found {observed}"
    return None


def _validate_matrix(
    tensor: torch.Tensor,
    *,
    name: str,
    width: int,
    rows: int | None = None,
) -> int:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if tensor.ndim != 2 or int(tensor.shape[1]) != width:
        raise ValueError(f"{name} must have shape [rows, {width}]")
    observed = int(tensor.shape[0])
    if observed <= 0:
        raise ValueError(f"{name} must contain at least one row")
    if rows is not None and observed != rows:
        raise ValueError(f"{name} row count must equal {rows}")
    if not tensor.is_cuda or not tensor.is_contiguous():
        raise ValueError(f"{name} must be a contiguous CUDA tensor")
    if tensor.requires_grad:
        raise ValueError(f"{name} must be detached from autograd")
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"{name} must be {_ALIGNMENT}-byte aligned")
    return observed


def _validate_derivatives(
    tensor: torch.Tensor,
    *,
    rows: int,
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("derivatives must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise TypeError("derivatives must have dtype torch.float32")
    if tuple(tensor.shape) != (rows, _HIDDEN_LAYERS, _HIDDEN_WIDTH):
        raise ValueError(f"derivatives must have shape [{rows}, 3, 64]")
    if (
        not tensor.is_cuda
        or tensor.device != device
        or not tensor.is_contiguous()
        or tensor.requires_grad
    ):
        raise ValueError(
            "derivatives must be detached contiguous CUDA storage on the source device"
        )
    if tensor.data_ptr() % _ALIGNMENT:
        raise ValueError(f"derivatives must be {_ALIGNMENT}-byte aligned")


def _validate_planes(
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    device: torch.device,
) -> None:
    for index, plane in enumerate(planes):
        name = f"weight_p{index}"
        if not isinstance(plane, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if plane.dtype != torch.bfloat16:
            raise TypeError(f"{name} must have dtype torch.bfloat16")
        if tuple(plane.shape) != (
            _HIDDEN_LAYERS,
            _HIDDEN_WIDTH,
            _HIDDEN_WIDTH,
        ):
            raise ValueError(f"{name} must have shape [3, 64, 64]")
        if not plane.is_cuda or plane.device != device or not plane.is_contiguous():
            raise ValueError(f"{name} must be contiguous on the source CUDA device")
        if plane.requires_grad or plane.data_ptr() % _ALIGNMENT:
            raise ValueError(f"{name} must be frozen and aligned")


def _as_matrix3(tensor: torch.Tensor) -> torch.Tensor:
    rows, width = (int(value) for value in tensor.shape)
    return tensor.as_strided((rows, width, 1), (*tensor.stride(), 0))


def _as_derivative3(tensor: torch.Tensor) -> torch.Tensor:
    rows = int(tensor.shape[0])
    return tensor.as_strided(
        (rows, _HIDDEN_WIDTH, _HIDDEN_LAYERS),
        (tensor.stride(0), tensor.stride(2), tensor.stride(1)),
    )


def _as_weight3(tensor: torch.Tensor) -> torch.Tensor:
    """Expose one packed ``[layer,N,K]`` dX plane as ``[N,K,layer]``."""
    return tensor.permute(1, 2, 0)


def _overlaps(left: torch.Tensor, right: torch.Tensor) -> bool:
    return bool(torch._C._overlaps(left, right))


def _require_disjoint_output(
    output: torch.Tensor,
    source: torch.Tensor,
    derivatives: torch.Tensor,
    planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    inputs = (("grad_hidden", source), ("derivatives", derivatives))
    inputs += tuple((f"weight_p{index}", plane) for index, plane in enumerate(planes))
    for name, tensor in inputs:
        if _overlaps(output, tensor):
            raise ValueError(f"grad_input must not overlap {name}")


def _compile_key(tensors: tuple[torch.Tensor, ...]) -> _CompileKey:
    index = tensors[0].device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    dynamic_rows = cute.sym_int32()
    fake_grad_hidden = make_fake_tensor(
        cutlass.Float32,
        (dynamic_rows, _HIDDEN_WIDTH, 1),
        key.layouts[0],
        assumed_align=_ALIGNMENT,
    )
    fake_derivative = make_fake_tensor(
        cutlass.Float32,
        (dynamic_rows, _HIDDEN_WIDTH, _HIDDEN_LAYERS),
        key.layouts[1],
        assumed_align=_ALIGNMENT,
    )
    fake_weights = tuple(
        make_fake_tensor(
            cutlass.BFloat16,
            (_HIDDEN_WIDTH, _HIDDEN_WIDTH, _HIDDEN_LAYERS),
            layout,
            assumed_align=_ALIGNMENT,
        )
        for layout in key.layouts[2:5]
    )
    fake_grad_input = make_fake_tensor(
        cutlass.Float32,
        (dynamic_rows, _RADIAL_INPUT_WIDTH, 1),
        key.layouts[5],
        assumed_align=_ALIGNMENT,
    )
    operation = _Sm80HiddenRadialDxBF16x6()
    compiled = compile_kernel(
        cute.compile,
        operation,
        fake_grad_hidden,
        fake_derivative,
        *fake_weights,
        fake_grad_input,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def run_dx_into(
    grad_hidden: torch.Tensor,
    derivatives: torch.Tensor,
    weight_p0: torch.Tensor,
    weight_p1: torch.Tensor,
    weight_p2: torch.Tensor,
    grad_input: torch.Tensor,
) -> torch.Tensor:
    """Evaluate hidden-chain dX into caller-owned FP32 ``[P,10]`` storage.

    ``weight_p*`` must be the direction-specific dX BF16x6 planes with shape
    ``[3,64,64]``; they are not the forward packed planes.
    """
    if cuda_autocast_enabled():
        raise RuntimeError("CUDA autocast must be disabled for hidden radial BF16x6")
    rows = _validate_matrix(
        grad_hidden,
        name="grad_hidden",
        width=_HIDDEN_WIDTH,
    )
    _validate_derivatives(derivatives, rows=rows, device=grad_hidden.device)
    planes = (weight_p0, weight_p1, weight_p2)
    _validate_planes(planes, device=grad_hidden.device)
    _validate_matrix(
        grad_input,
        name="grad_input",
        width=_RADIAL_INPUT_WIDTH,
        rows=rows,
    )
    if grad_input.device != grad_hidden.device:
        raise ValueError("grad_input must be on the grad_hidden device")
    if rows > _INT32_MAX // (_HIDDEN_LAYERS * _HIDDEN_WIDTH):
        raise ValueError("flattened derivative address range exceeds signed int32")
    _require_disjoint_output(grad_input, grad_hidden, derivatives, planes)
    reason = _unavailable_reason(grad_hidden.device)
    if reason is not None:
        raise RuntimeError(reason)

    runtime = (
        _as_matrix3(grad_hidden.detach()),
        _as_derivative3(derivatives.detach()),
        *tuple(_as_weight3(plane) for plane in planes),
        _as_matrix3(grad_input),
    )
    key = _compile_key(runtime)
    with torch.cuda.device(grad_hidden.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(grad_hidden.device)
        compiled(*runtime, CUstream(stream))
    return grad_input


def run_dx(
    grad_hidden: torch.Tensor,
    derivatives: torch.Tensor,
    weight_p0: torch.Tensor,
    weight_p1: torch.Tensor,
    weight_p2: torch.Tensor,
) -> torch.Tensor:
    """Allocate FP32 ``[P,10]`` storage and evaluate hidden-chain dX."""
    output = torch.empty(
        (grad_hidden.shape[0], _RADIAL_INPUT_WIDTH),
        dtype=torch.float32,
        device=grad_hidden.device,
    )
    return run_dx_into(
        grad_hidden,
        derivatives,
        weight_p0,
        weight_p1,
        weight_p2,
        output,
    )


def compiled_artifact_count() -> int:
    """Return the number of process-local symbolic-row artifacts."""
    with _LOCK:
        return len(_CACHE)


__all__ = (
    "BACKEND",
    "CUTE_AVAILABLE",
    "compiled_artifact_count",
    "run_dx",
    "run_dx_into",
)
