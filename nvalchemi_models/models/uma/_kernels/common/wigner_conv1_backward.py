# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The generated visitor follows the packed Wigner/radial adjoint contract of the
# hand-unrolled producer, whose adapted expressions are annotated in
# wigner_conv1_backward_warp_owned.py. That contract descends from FairChem's
# MIT-licensed wigner_conv1_fused_bwd_kernel in
# src/fairchem/core/models/uma/triton/kernels.py.
# Upstream: https://github.com/FAIR-Chem/fairchem
# Release: fairchem_core-2.23.0.
# Source revision: db9b17fc6eff8bd167fc2174fddc8f43bab34629.
# This records implementation lineage, not source ownership of matrix algebra.
# Original FairChem portions remain MIT; NVIDIA modifications are licensed under
# Apache-2.0. NVIDIA descriptor generation, CuTe memory
# operations, layouts, reductions, and launch schedules retain the file license.
# See .licenses/FairChem-MIT.txt.

"""CuTe DSL adjoint for UMA's fused Wigner-to-Conv1 producer.

The direct visitor avoids the large edgewise staging tensor. UMA-S uses a
shared hand-unrolled warp-owned adjoint; larger registered models use the
matched descriptor-generated visitor.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models._kernels.fastf32._compilation import compile_kernel
from nvalchemi_models._kernels.fastf32.runtime import (
    _ALIGNMENT,
    _unavailable_reason,
    _validate_tensor,
)
from nvalchemi_models.models.uma._kernels._indices import compact_indices
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, get_uma_spec
from nvalchemi_models.models.uma._kernels.wigner_conv1_layout import (
    WignerConv1Layout,
    make_wigner_conv1_layout,
)

_CHANNELS = 128
_DOUBLED_CHANNELS = 2 * _CHANNELS
_THREADS = _CHANNELS
_WARPS = _THREADS // 32


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
except Exception as exc:  # pragma: no cover - optional GPU dependency
    CUTE_AVAILABLE = False
    _IMPORT_ERROR: Exception | None = exc
else:
    CUTE_AVAILABLE = True
    _IMPORT_ERROR = None
    from nvalchemi_models.models.uma._kernels.common.wigner_conv1_backward_warp_owned import (
        WarpOwnedWignerConv1Backward,
    )


@dataclass(frozen=True, slots=True)
class _CompileKey:
    spec_key: str
    device_index: int
    architecture: tuple[int, int]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    @cute.jit
    def _store_warp_partial(
        partials: cute.Tensor,
        warp_idx: cutlass.Int32,
        lane_idx: cutlass.Int32,
        entry: int,
        value: cutlass.Float32,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Reduce one dW entry within a warp and stage its four CTA partials."""
        reduced = cute.arch.warp_reduction_sum(
            value,
            threads_in_group=32,
            loc=loc,
            ip=ip,
        )
        if lane_idx == 0:
            partials[(warp_idx, entry)] = reduced

    @cute.jit
    def _store_cta_sum(
        grad_wigner: cute.Tensor,
        partials: cute.Tensor,
        edge: cutlass.Int32,
        thread_idx: cutlass.Int32,
        entry: int,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Let one warp-zero lane combine the four partials for one dW entry."""
        owner_lane = entry % 32
        if thread_idx == owner_lane:
            grad_wigner[(edge, entry)] = (
                partials[(0, entry)]
                + partials[(1, entry)]
                + partials[(2, entry)]
                + partials[(3, entry)]
            )

    @cute.jit
    def _load_output_gradient(
        mGm0: cute.Tensor,
        mGm1: cute.Tensor,
        mGm2: cute.Tensor,
        edge: cutlass.Int32,
        mode: int,
        output_row: int,
        thread_idx: cutlass.Int32,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> tuple[cutlass.Float32, cutlass.Float32]:
        """Load one packed source/target gradient selected at compile time."""
        if cutlass.const_expr(mode == 0):
            source = mGm0[(edge, output_row * _DOUBLED_CHANNELS + thread_idx)]
            target = mGm0[(edge, output_row * _DOUBLED_CHANNELS + _CHANNELS + thread_idx)]
        elif cutlass.const_expr(mode == 1):
            source = mGm1[(edge, output_row * _DOUBLED_CHANNELS + thread_idx)]
            target = mGm1[(edge, output_row * _DOUBLED_CHANNELS + _CHANNELS + thread_idx)]
        else:
            source = mGm2[(edge, output_row * _DOUBLED_CHANNELS + thread_idx)]
            target = mGm2[(edge, output_row * _DOUBLED_CHANNELS + _CHANNELS + thread_idx)]
        return source, target

    class _WignerConv1BackwardDirectGenerated:
        """Matched one-edge CTA adjoint generated from the producer layout."""

        def __init__(self, layout: WignerConv1Layout) -> None:
            self.full_rows = layout.spec.full_rows
            self.wigner_width = layout.spec.compact_wigner_width
            self.degrees = layout.degrees
            self.max_input_rows = layout.max_input_rows
            self.max_retained_rows = layout.max_retained_rows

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
            partial_layout = cute.make_layout(
                (_WARPS, self.wigner_width),
                stride=(self.wigner_width, 1),
            )

            @cute.struct
            class SharedStorage:
                wigner_partials: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float32,
                        cute.cosize(partial_layout),
                    ],
                    16,
                ]

            self.shared_storage = SharedStorage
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
                partial_layout,
            ).launch(
                grid=[mGm0.shape[0], 1, 1],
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
            partial_layout: cute.Layout,
        ) -> None:
            thread_idx, _, _ = cute.arch.thread_idx()
            edge, _, _ = cute.arch.block_idx()
            lane_idx = cute.arch.lane_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            allocator = cutlass.memory.SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sWignerPartials = storage.wigner_partials.get_tensor(partial_layout)

            source = mSourceIndex[edge].to(cutlass.Int32)
            target = mTargetIndex[edge].to(cutlass.Int32)
            source_values = cute.make_rmem_tensor(
                (self.max_input_rows,),
                cutlass.Float32,
            )
            target_values = cute.make_rmem_tensor(
                (self.max_input_rows,),
                cutlass.Float32,
            )
            source_y = cute.make_rmem_tensor(
                (self.max_retained_rows,),
                cutlass.Float32,
            )
            target_y = cute.make_rmem_tensor(
                (self.max_retained_rows,),
                cutlass.Float32,
            )
            source_g = cute.make_rmem_tensor(
                (self.max_retained_rows,),
                cutlass.Float32,
            )
            target_g = cute.make_rmem_tensor(
                (self.max_retained_rows,),
                cutlass.Float32,
            )
            source_gy = cute.make_rmem_tensor(
                (self.max_retained_rows,),
                cutlass.Float32,
            )
            target_gy = cute.make_rmem_tensor(
                (self.max_retained_rows,),
                cutlass.Float32,
            )
            weights = cute.make_rmem_tensor(
                (self.max_retained_rows, self.max_input_rows),
                cutlass.Float32,
            )

            for degree_index in cutlass.range_constexpr(len(self.degrees)):
                degree = self.degrees[degree_index]
                for input_row in cutlass.range_constexpr(degree.input_rows):
                    full_row = degree.input_row_start + input_row
                    source_values[input_row] = mX[(source, full_row, thread_idx)]
                    target_values[input_row] = mX[(target, full_row, thread_idx)]
                for output_index in cutlass.range_constexpr(len(degree.outputs_l_order)):
                    output = degree.outputs_l_order[output_index]
                    for input_row in cutlass.range_constexpr(degree.input_rows):
                        weights[(output.retained_row, input_row)] = mWigner[
                            (edge, output.wigner_row_start + input_row)
                        ]

                # Recompute W @ x and form the retained L-major adjoints.
                for output_index in cutlass.range_constexpr(len(degree.outputs_l_order)):
                    output = degree.outputs_l_order[output_index]
                    y_source = weights[(output.retained_row, 0)] * source_values[0]
                    y_target = weights[(output.retained_row, 0)] * target_values[0]
                    for input_row in cutlass.range_constexpr(1, degree.input_rows):
                        weight = weights[(output.retained_row, input_row)]
                        y_source += weight * source_values[input_row]
                        y_target += weight * target_values[input_row]
                    g_source, g_target = _load_output_gradient(
                        mGm0,
                        mGm1,
                        mGm2,
                        edge,
                        output.mode,
                        output.output_row,
                        thread_idx,
                    )
                    radial_source = mRadial[
                        (
                            edge,
                            output.radial_row * _DOUBLED_CHANNELS + thread_idx,
                        )
                    ]
                    radial_target = mRadial[
                        (
                            edge,
                            output.radial_row * _DOUBLED_CHANNELS + _CHANNELS + thread_idx,
                        )
                    ]
                    retained_row = output.retained_row
                    source_y[retained_row] = y_source
                    target_y[retained_row] = y_target
                    source_g[retained_row] = g_source
                    target_g[retained_row] = g_target
                    source_gy[retained_row] = g_source * radial_source
                    target_gy[retained_row] = g_target * radial_target

                # +m precedes -m, matching the packed model reduction order.
                for group_index in cutlass.range_constexpr(len(degree.radial_groups)):
                    group = degree.radial_groups[group_index]
                    first = group.outputs[0]
                    first_row = first.retained_row
                    grad_radial_source = source_g[first_row] * source_y[first_row]
                    grad_radial_target = target_g[first_row] * target_y[first_row]
                    if cutlass.const_expr(len(group.outputs) == 2):
                        second_row = group.outputs[1].retained_row
                        grad_radial_source += source_g[second_row] * source_y[second_row]
                        grad_radial_target += target_g[second_row] * target_y[second_row]
                    mGradRadial[
                        (
                            edge,
                            group.radial_row * _DOUBLED_CHANNELS + thread_idx,
                        )
                    ] = grad_radial_source
                    mGradRadial[
                        (
                            edge,
                            group.radial_row * _DOUBLED_CHANNELS + _CHANNELS + thread_idx,
                        )
                    ] = grad_radial_target

                # Apply W.T in compact-row order and accumulate both endpoints.
                for input_row in cutlass.range_constexpr(degree.input_rows):
                    first = degree.outputs_l_order[0]
                    weight = weights[(first.retained_row, input_row)]
                    dx_source = weight * source_gy[first.retained_row]
                    dx_target = weight * target_gy[first.retained_row]
                    for output_index in cutlass.range_constexpr(1, len(degree.outputs_l_order)):
                        output = degree.outputs_l_order[output_index]
                        weight = weights[(output.retained_row, input_row)]
                        dx_source += weight * source_gy[output.retained_row]
                        dx_target += weight * target_gy[output.retained_row]
                    full_row = degree.input_row_start + input_row
                    source_offset = (
                        source * (self.full_rows * _CHANNELS) + full_row * _CHANNELS + thread_idx
                    )
                    target_offset = (
                        target * (self.full_rows * _CHANNELS) + full_row * _CHANNELS + thread_idx
                    )
                    cute.arch.atomic_add(
                        mGradX.iterator + source_offset,
                        dx_source,
                        sem="relaxed",
                        scope="gpu",
                    )
                    cute.arch.atomic_add(
                        mGradX.iterator + target_offset,
                        dx_target,
                        sem="relaxed",
                        scope="gpu",
                    )

                # dW = gy_src @ x_src.T + gy_tgt @ x_tgt.T.
                for output_index in cutlass.range_constexpr(len(degree.outputs_l_order)):
                    output = degree.outputs_l_order[output_index]
                    for input_row in cutlass.range_constexpr(degree.input_rows):
                        entry = output.wigner_row_start + input_row
                        _store_warp_partial(
                            sWignerPartials,
                            warp_idx,
                            lane_idx,
                            entry,
                            source_gy[output.retained_row] * source_values[input_row]
                            + target_gy[output.retained_row] * target_values[input_row],
                        )

            cute.arch.sync_threads()
            for entry in cutlass.range_constexpr(self.wigner_width):
                _store_cta_sum(
                    mGradWigner,
                    sWignerPartials,
                    edge,
                    thread_idx,
                    entry,
                )


def _availability_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - Failed optional import records its original exception.
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    return _unavailable_reason(device)


def _validate_alignment(tensor: torch.Tensor, *, name: str, alignment: int) -> None:
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} storage must be {alignment}-byte aligned")


def _compile_key(
    tensors: tuple[torch.Tensor, ...],
    spec: UMASpec,
) -> _CompileKey:
    index = tensors[0].device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        spec_key=spec.key,
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


def _fake_tensor(
    dtype: type[Any],
    shape: tuple[Any, ...],
    strides: tuple[int, ...],
    *,
    alignment: int = _ALIGNMENT,
) -> Any:
    return make_fake_tensor(dtype, shape, strides, assumed_align=alignment)


def _make_operation(_key: _CompileKey, spec: UMASpec) -> Any:
    """Select the model-layout leaf without changing the runtime contract."""
    if spec == UMA_S:
        # Four independent edge warps avoid CTA-wide reduction and barriers.
        return WarpOwnedWignerConv1Backward()
    return _WignerConv1BackwardDirectGenerated(make_wigner_conv1_layout(spec))


def _get_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        spec = get_uma_spec(key.spec_key)
        edges = cute.sym_int32()
        nodes = cute.sym_int32()
        gm_widths = spec.conv1_input_widths
        fake_tensors = (
            _fake_tensor(cutlass.Float32, (edges, gm_widths[0]), key.layouts[0]),
            _fake_tensor(cutlass.Float32, (edges, gm_widths[1]), key.layouts[1]),
            _fake_tensor(cutlass.Float32, (edges, gm_widths[2]), key.layouts[2]),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.compact_wigner_width),
                key.layouts[3],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_radial_width),
                key.layouts[4],
            ),
            _fake_tensor(
                cutlass.Float32,
                (nodes, spec.full_rows, spec.sphere_channels),
                key.layouts[5],
            ),
            _fake_tensor(
                cutlass.Int32,
                (edges,),
                key.layouts[6],
                alignment=4,
            ),
            _fake_tensor(
                cutlass.Int32,
                (edges,),
                key.layouts[7],
                alignment=4,
            ),
            _fake_tensor(
                cutlass.Float32,
                (nodes, spec.full_rows, spec.sphere_channels),
                key.layouts[8],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.compact_wigner_width),
                key.layouts[9],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_radial_width),
                key.layouts[10],
            ),
        )
        operation = _make_operation(key, spec)
        compiled = compile_kernel(
            cute.compile,
            operation,
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = compiled
        return compiled


def run_wigner_conv1_backward_direct_out(
    gm0: torch.Tensor,
    gm1: torch.Tensor,
    gm2: torch.Tensor,
    wigner_flat: torch.Tensor,
    radial: torch.Tensor,
    x_full: torch.Tensor,
    edge_index: torch.Tensor,
    grad_x: torch.Tensor,
    grad_wigner: torch.Tensor,
    grad_radial: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> None:
    """Fill preallocated gradients with the direct producer adjoint.

    ``grad_x`` must be zero initialized because the kernel atomically accumulates
    into nodes. Each CTA overwrites all compact Wigner and radial entries.
    """
    edge_index = compact_indices(edge_index, name="edge_index")
    spec = get_uma_spec(spec.key)
    specifications = (
        ("gm0", gm0, torch.float32, 2),
        ("gm1", gm1, torch.float32, 2),
        ("gm2", gm2, torch.float32, 2),
        ("wigner_flat", wigner_flat, torch.float32, 2),
        ("radial", radial, torch.float32, 2),
        ("x_full", x_full, torch.float32, 3),
        ("edge_index", edge_index, torch.int32, 2),
        ("grad_x", grad_x, torch.float32, 3),
        ("grad_wigner", grad_wigner, torch.float32, 2),
        ("grad_radial", grad_radial, torch.float32, 2),
    )
    for name, tensor, dtype, ndim in specifications:
        _validate_tensor(tensor, name=name, dtype=dtype, ndim=ndim)

    edges = int(gm0.shape[0])
    nodes = int(x_full.shape[0])
    expected_shapes = (
        ("gm0", gm0, (edges, spec.conv1_input_widths[0])),
        ("gm1", gm1, (edges, spec.conv1_input_widths[1])),
        ("gm2", gm2, (edges, spec.conv1_input_widths[2])),
        ("wigner_flat", wigner_flat, (edges, spec.compact_wigner_width)),
        ("radial", radial, (edges, spec.conv1_radial_width)),
        ("x_full", x_full, (nodes, spec.full_rows, spec.sphere_channels)),
        ("edge_index", edge_index, (2, edges)),
        ("grad_x", grad_x, (nodes, spec.full_rows, spec.sphere_channels)),
        ("grad_wigner", grad_wigner, (edges, spec.compact_wigner_width)),
        ("grad_radial", grad_radial, (edges, spec.conv1_radial_width)),
    )
    for name, tensor, expected in expected_shapes:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {list(expected)}")
    if edges <= 0:
        raise ValueError("the producer backward requires at least one edge")
    if nodes <= 0:
        raise ValueError("x_full must contain at least one node")

    device = gm0.device
    for name, tensor, _, _ in specifications:
        if tensor.device != device:
            raise ValueError("all producer-backward tensors must share a CUDA device")
        _validate_alignment(
            tensor,
            name=name,
            alignment=4 if name == "edge_index" else _ALIGNMENT,
        )

    reason = _availability_reason(device)
    if reason is not None:
        raise RuntimeError(reason)

    # Split the public [2,E] index into zero-copy stride-one views. Keeping the
    # row pitch out of CuTe's layout key lets one artifact serve every edge count.
    source_index, target_index = edge_index.detach().unbind(0)
    runtime_tensors = (
        gm0.detach(),
        gm1.detach(),
        gm2.detach(),
        wigner_flat.detach(),
        radial.detach(),
        x_full.detach(),
        source_index,
        target_index,
        grad_x,
        grad_wigner,
        grad_radial,
    )

    with torch.cuda.device(device):
        compiled = _get_compiled(_compile_key(runtime_tensors, spec))
        stream = torch.cuda.current_stream(device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))


def run_wigner_conv1_backward_direct(
    gm0: torch.Tensor,
    gm1: torch.Tensor,
    gm2: torch.Tensor,
    wigner_flat: torch.Tensor,
    radial: torch.Tensor,
    x_full: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate outputs for direct kernel benchmarks outside compiled models."""
    grad_x = torch.zeros_like(x_full)
    grad_wigner = torch.empty_like(wigner_flat)
    grad_radial = torch.empty_like(radial)
    run_wigner_conv1_backward_direct_out(
        gm0,
        gm1,
        gm2,
        wigner_flat,
        radial,
        x_full,
        edge_index,
        grad_x,
        grad_wigner,
        grad_radial,
        spec=spec,
    )
    return grad_x, grad_wigner, grad_radial


__all__ = [
    "run_wigner_conv1_backward_direct",
    "run_wigner_conv1_backward_direct_out",
]
