# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared CuTe DSL edge-degree consumer for registered UMA geometries.

Forward assigns one warp to each target-major segment and accumulates directly
into node rows. Backward assigns one warp to each edge, so radial and compact
Wigner gradients use deterministic unique writes.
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
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec

_VECTOR_CHANNELS = 4
_THREADS = 32


@dataclass(frozen=True, slots=True)
class _EdgeDegreeGeometry:
    """Compile-time m=0 inverse-Wigner layout for one UMA spec."""

    channels: int
    full_rows: int
    radial_rows: int
    radial_width: int
    wigner_width: int
    inverse_rescale: float
    degree_row_counts: tuple[int, ...]
    degree_row_offsets: tuple[int, ...]
    m0_wigner_indices: tuple[int, ...]


def _geometry_from_spec(spec: UMASpec) -> _EdgeDegreeGeometry:
    """Lower the immutable model spec to the compact m=0 consumer table."""
    if not isinstance(spec, UMASpec):
        raise TypeError("spec must be a UMASpec")
    if spec.sphere_channels != _THREADS * _VECTOR_CHANNELS:
        raise ValueError(
            f"edge-degree CuTe requires exactly {_THREADS * _VECTOR_CHANNELS} sphere channels"
        )

    m0_wigner_indices: list[int] = []
    for degree, ((full_rows, retained_rows), block_offset) in enumerate(
        zip(
            spec.compact_wigner_inverse_shapes,
            spec.compact_wigner_offsets,
            strict=True,
        )
    ):
        m0_column = min(degree, spec.mmax)
        m0_wigner_indices.extend(
            block_offset + output_row * retained_rows + m0_column for output_row in range(full_rows)
        )

    return _EdgeDegreeGeometry(
        channels=spec.sphere_channels,
        full_rows=spec.full_rows,
        radial_rows=spec.m_degree_counts[0],
        radial_width=spec.edge_degree_radial_width,
        wigner_width=spec.compact_wigner_width,
        inverse_rescale=1.0 / float(spec.edge_degree_rescale),
        degree_row_counts=spec.degree_row_counts,
        degree_row_offsets=spec.degree_row_offsets,
        m0_wigner_indices=tuple(m0_wigner_indices),
    )


try:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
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
    spec_cache_key: tuple[int | float, ...]
    geometry: _EdgeDegreeGeometry


_LOCK = threading.RLock()
_FORWARD_CACHE: dict[_CompileKey, Any] = {}
_BACKWARD_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _load_row_128(
        tensor: cute.Tensor,
        row: cutlass.Int32,
        thr_copy: cute.ThrCopy,
        tiled_copy: cute.TiledCopy,
        *,
        loc=None,
        ip=None,
    ) -> cute.Tensor:
        """Load one aligned 128-channel row as one float4 per lane."""
        tile = cute.local_tile(
            tensor,
            (1, _THREADS * _VECTOR_CHANNELS),
            (row, 0),
            loc=loc,
            ip=ip,
        )
        partition = thr_copy.partition_S(tile, loc=loc, ip=ip)
        fragment = cute.make_fragment_like(partition, loc=loc, ip=ip)
        cute.copy(tiled_copy, partition, fragment, loc=loc, ip=ip)
        return fragment

    @cutlass.dsl_user_op
    def _store_row_128(
        tensor: cute.Tensor,
        row: cutlass.Int32,
        fragment: cute.Tensor,
        thr_copy: cute.ThrCopy,
        tiled_copy: cute.TiledCopy,
        *,
        loc=None,
        ip=None,
    ) -> None:
        """Store one float4 per lane into an aligned 128-channel row."""
        tile = cute.local_tile(
            tensor,
            (1, _THREADS * _VECTOR_CHANNELS),
            (row, 0),
            loc=loc,
            ip=ip,
        )
        partition = thr_copy.partition_D(tile, loc=loc, ip=ip)
        cute.copy(tiled_copy, fragment, partition, loc=loc, ip=ip)

    @cute.jit
    def _store_wigner_dot(
        grad_wigner: cute.Tensor,
        edge: cutlass.Int32,
        entry: int,
        grad_row: cute.Tensor,
        radial_row: cute.Tensor,
        lane_idx: cutlass.Int32,
        inverse_rescale: cutlass.Float32,
        *,
        loc: Any = None,
        ip: Any = None,
    ) -> None:
        """Reduce one channel dot product and write one selected Wigner entry."""
        partial = cutlass.Float32(0.0)
        for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
            partial += grad_row[value] * radial_row[value]
        reduced = cute.arch.warp_reduction_sum(
            partial,
            threads_in_group=_THREADS,
            loc=loc,
            ip=ip,
        )
        if lane_idx == 0:
            grad_wigner[(edge, entry)] = inverse_rescale * reduced

    def _make_vector_copy() -> cute.TiledCopy:
        vector_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float32,
            num_bits_per_copy=128,
        )
        # T(lane, value) -> channel = 4 * lane + value.
        return cute.make_tiled_copy_tv(
            vector_atom,
            cute.make_layout((1, _THREADS), stride=(_THREADS, 1)),
            cute.make_layout((1, _VECTOR_CHANNELS), stride=(_VECTOR_CHANNELS, 1)),
        )

    class _EdgeDegreeForward:
        """One-warp target visitor that fuses rotation, reduction, and residual."""

        def __init__(self, geometry: _EdgeDegreeGeometry) -> None:
            self.channels = geometry.channels
            self.full_rows = geometry.full_rows
            self.radial_rows = geometry.radial_rows
            self.inverse_rescale = geometry.inverse_rescale
            self.degree_row_counts = geometry.degree_row_counts
            self.degree_row_offsets = geometry.degree_row_offsets
            self.m0_wigner_indices = geometry.m0_wigner_indices

        @cute.jit
        def __call__(
            self,
            mNode: cute.Tensor,
            mRadial: cute.Tensor,
            mWigner: cute.Tensor,
            mTargetRowPtr: cute.Tensor,
            mOutput: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_copy = _make_vector_copy()
            self.kernel(
                mNode,
                mRadial,
                mWigner,
                mTargetRowPtr,
                mOutput,
                tiled_copy,
            ).launch(
                grid=[mNode.shape[0], 1, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mNode: cute.Tensor,
            mRadial: cute.Tensor,
            mWigner: cute.Tensor,
            mTargetRowPtr: cute.Tensor,
            mOutput: cute.Tensor,
            tiled_copy: cute.TiledCopy,
        ) -> None:
            node, _, _ = cute.arch.block_idx()
            lane_idx = cute.arch.lane_idx()
            thr_copy = tiled_copy.get_slice(lane_idx)

            node_rows = cute.make_tensor(
                mNode.iterator,
                cute.make_layout(
                    (mNode.shape[0] * self.full_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )
            output_rows = cute.make_tensor(
                mOutput.iterator,
                cute.make_layout(
                    (mOutput.shape[0] * self.full_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )
            radial_rows = cute.make_tensor(
                mRadial.iterator,
                cute.make_layout(
                    (mRadial.shape[0] * self.radial_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )

            accumulators = cute.make_rmem_tensor(
                (self.full_rows * _VECTOR_CHANNELS,),
                cutlass.Float32,
            )
            node_base = node * self.full_rows
            row_fragment = _load_row_128(
                node_rows,
                node_base,
                thr_copy,
                tiled_copy,
            )
            for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                accumulators[value] = row_fragment[value]
            for output_row in cutlass.range_constexpr(1, self.full_rows):
                row_fragment = _load_row_128(
                    node_rows,
                    node_base + output_row,
                    thr_copy,
                    tiled_copy,
                )
                for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                    accumulators[output_row * _VECTOR_CHANNELS + value] = row_fragment[value]

            edge_begin = mTargetRowPtr[(node,)].to(cutlass.Int32)
            edge_end = mTargetRowPtr[(node + 1,)].to(cutlass.Int32)
            inverse_rescale = cutlass.Float32(self.inverse_rescale)
            for edge_offset in cutlass.range(edge_end - edge_begin, unroll=1):
                edge = edge_begin + edge_offset
                radial_base = edge * self.radial_rows
                for degree in cutlass.range_constexpr(self.radial_rows):
                    radial_row = _load_row_128(
                        radial_rows,
                        radial_base + degree,
                        thr_copy,
                        tiled_copy,
                    )
                    degree_begin = self.degree_row_offsets[degree]
                    for local_row in cutlass.range_constexpr(self.degree_row_counts[degree]):
                        output_row = degree_begin + local_row
                        wigner_entry = self.m0_wigner_indices[output_row]
                        scale = inverse_rescale * mWigner[(edge, wigner_entry)]
                        for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                            accumulator = output_row * _VECTOR_CHANNELS + value
                            accumulators[accumulator] += scale * radial_row[value]

            for output_row in cutlass.range_constexpr(self.full_rows):
                for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                    row_fragment[value] = accumulators[output_row * _VECTOR_CHANNELS + value]
                _store_row_128(
                    output_rows,
                    node_base + output_row,
                    row_fragment,
                    thr_copy,
                    tiled_copy,
                )

    class _EdgeDegreeBackward:
        """One-warp edge adjoint with unique radial and Wigner writes."""

        def __init__(self, geometry: _EdgeDegreeGeometry) -> None:
            self.channels = geometry.channels
            self.full_rows = geometry.full_rows
            self.radial_rows = geometry.radial_rows
            self.wigner_width = geometry.wigner_width
            self.inverse_rescale = geometry.inverse_rescale
            self.degree_row_counts = geometry.degree_row_counts
            self.degree_row_offsets = geometry.degree_row_offsets
            self.m0_wigner_indices = geometry.m0_wigner_indices

        @cute.jit
        def __call__(
            self,
            mGradNode: cute.Tensor,
            mRadial: cute.Tensor,
            mWigner: cute.Tensor,
            mScatterTarget: cute.Tensor,
            mGradRadial: cute.Tensor,
            mGradWigner: cute.Tensor,
            stream: CUstream,
        ) -> None:
            tiled_copy = _make_vector_copy()
            self.kernel(
                mGradNode,
                mRadial,
                mWigner,
                mScatterTarget,
                mGradRadial,
                mGradWigner,
                tiled_copy,
            ).launch(
                grid=[mRadial.shape[0], 1, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mGradNode: cute.Tensor,
            mRadial: cute.Tensor,
            mWigner: cute.Tensor,
            mScatterTarget: cute.Tensor,
            mGradRadial: cute.Tensor,
            mGradWigner: cute.Tensor,
            tiled_copy: cute.TiledCopy,
        ) -> None:
            edge, _, _ = cute.arch.block_idx()
            lane_idx = cute.arch.lane_idx()
            thr_copy = tiled_copy.get_slice(lane_idx)

            grad_node_rows = cute.make_tensor(
                mGradNode.iterator,
                cute.make_layout(
                    (mGradNode.shape[0] * self.full_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )
            radial_rows = cute.make_tensor(
                mRadial.iterator,
                cute.make_layout(
                    (mRadial.shape[0] * self.radial_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )
            grad_radial_rows = cute.make_tensor(
                mGradRadial.iterator,
                cute.make_layout(
                    (mGradRadial.shape[0] * self.radial_rows, self.channels),
                    stride=(self.channels, 1),
                ),
            )

            target = mScatterTarget[(edge,)].to(cutlass.Int32)
            grad_base = target * self.full_rows
            radial_base = edge * self.radial_rows
            inverse_rescale = cutlass.Float32(self.inverse_rescale)

            # The edge-owning warp covers the entire compact row, allowing an
            # empty allocation without a separate memset kernel.
            zero_rounds = (self.wigner_width + _THREADS - 1) // _THREADS
            for zero_round in cutlass.range_constexpr(zero_rounds):
                entry = zero_round * _THREADS + lane_idx
                if entry < self.wigner_width:
                    mGradWigner[(edge, entry)] = cutlass.Float32(0.0)
            cute.arch.sync_threads()

            for degree in cutlass.range_constexpr(self.radial_rows):
                radial_row = _load_row_128(
                    radial_rows,
                    radial_base + degree,
                    thr_copy,
                    tiled_copy,
                )
                grad_radial = cute.make_fragment_like(radial_row)
                grad_radial.fill(0.0)
                degree_begin = self.degree_row_offsets[degree]
                for local_row in cutlass.range_constexpr(self.degree_row_counts[degree]):
                    output_row = degree_begin + local_row
                    wigner_entry = self.m0_wigner_indices[output_row]
                    grad_row = _load_row_128(
                        grad_node_rows,
                        grad_base + output_row,
                        thr_copy,
                        tiled_copy,
                    )
                    wigner_value = inverse_rescale * mWigner[(edge, wigner_entry)]
                    for value in cutlass.range_constexpr(_VECTOR_CHANNELS):
                        grad_radial[value] += wigner_value * grad_row[value]
                    _store_wigner_dot(
                        mGradWigner,
                        edge,
                        wigner_entry,
                        grad_row,
                        radial_row,
                        lane_idx,
                        inverse_rescale,
                    )
                _store_row_128(
                    grad_radial_rows,
                    radial_base + degree,
                    grad_radial,
                    thr_copy,
                    tiled_copy,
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
    *,
    spec: UMASpec,
) -> _CompileKey:
    index = tensors[0].device.index
    if index is None:
        index = torch.cuda.current_device()
    return _CompileKey(
        device_index=index,
        architecture=torch.cuda.get_device_capability(index),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
        spec_cache_key=spec.cache_key,
        geometry=_geometry_from_spec(spec),
    )


def _fake_tensor(
    dtype: type[Any],
    shape: tuple[Any, ...],
    strides: tuple[int, ...],
    *,
    alignment: int = _ALIGNMENT,
) -> Any:
    return make_fake_tensor(dtype, shape, strides, assumed_align=alignment)


def _get_forward_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _FORWARD_CACHE.get(key)
        if cached is not None:
            return cached

        edges = cute.sym_int32()
        nodes = cute.sym_int32()
        row_boundaries = cute.sym_int32()
        geometry = key.geometry
        fake_tensors = (
            _fake_tensor(
                cutlass.Float32,
                (nodes, geometry.full_rows, geometry.channels),
                key.layouts[0],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, geometry.radial_width),
                key.layouts[1],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, geometry.wigner_width),
                key.layouts[2],
            ),
            _fake_tensor(
                cutlass.Int32,
                (row_boundaries,),
                key.layouts[3],
                alignment=4,
            ),
            _fake_tensor(
                cutlass.Float32,
                (nodes, geometry.full_rows, geometry.channels),
                key.layouts[4],
            ),
        )
        compiled = compile_kernel(
            cute.compile,
            _EdgeDegreeForward(geometry),
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _FORWARD_CACHE[key] = compiled
        return compiled


def _get_backward_compiled(key: _CompileKey) -> Any:
    with _LOCK:
        cached = _BACKWARD_CACHE.get(key)
        if cached is not None:
            return cached

        edges = cute.sym_int32()
        nodes = cute.sym_int32()
        geometry = key.geometry
        fake_tensors = (
            _fake_tensor(
                cutlass.Float32,
                (nodes, geometry.full_rows, geometry.channels),
                key.layouts[0],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, geometry.radial_width),
                key.layouts[1],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, geometry.wigner_width),
                key.layouts[2],
            ),
            _fake_tensor(cutlass.Int32, (edges,), key.layouts[3], alignment=4),
            _fake_tensor(
                cutlass.Float32,
                (edges, geometry.radial_width),
                key.layouts[4],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, geometry.wigner_width),
                key.layouts[5],
            ),
        )
        compiled = compile_kernel(
            cute.compile,
            _EdgeDegreeBackward(geometry),
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _BACKWARD_CACHE[key] = compiled
        return compiled


def _validate_common_inputs(
    node: torch.Tensor,
    radial: torch.Tensor,
    wigner: torch.Tensor,
    *,
    geometry: _EdgeDegreeGeometry,
) -> tuple[int, int, torch.device]:
    specifications = (
        ("node", node, torch.float32, 3),
        ("radial", radial, torch.float32, 2),
        ("wigner", wigner, torch.float32, 2),
    )
    for name, tensor, dtype, ndim in specifications:
        _validate_tensor(tensor, name=name, dtype=dtype, ndim=ndim)

    nodes = int(node.shape[0])
    edges = int(radial.shape[0])
    expected_shapes = (
        ("node", node, (nodes, geometry.full_rows, geometry.channels)),
        ("radial", radial, (edges, geometry.radial_width)),
        ("wigner", wigner, (edges, geometry.wigner_width)),
    )
    for name, tensor, expected in expected_shapes:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {list(expected)}")

    device = node.device
    for name, tensor, _, _ in specifications:
        if tensor.device != device:
            raise ValueError("all edge-degree tensors must share a CUDA device")
        _validate_alignment(tensor, name=name, alignment=_ALIGNMENT)
    return nodes, edges, device


def run_edge_degree_forward(
    node: torch.Tensor,
    radial: torch.Tensor,
    wigner: torch.Tensor,
    target_row_ptr: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> torch.Tensor:
    """Accumulate target-major edge-degree messages directly into node rows."""
    target_row_ptr = compact_indices(target_row_ptr, name="target_row_ptr")
    geometry = _geometry_from_spec(spec)
    nodes, edges, device = _validate_common_inputs(
        node,
        radial,
        wigner,
        geometry=geometry,
    )
    _validate_tensor(
        target_row_ptr,
        name="target_row_ptr",
        dtype=torch.int32,
        ndim=1,
    )
    if tuple(target_row_ptr.shape) != (nodes + 1,):
        raise ValueError("target_row_ptr must have shape [nodes + 1]")
    if target_row_ptr.device != device:
        raise ValueError("target_row_ptr must share the node tensor's CUDA device")
    _validate_alignment(target_row_ptr, name="target_row_ptr", alignment=4)

    output = torch.empty_like(node)
    if nodes == 0:
        if edges != 0:
            raise ValueError("a zero-node segment descriptor cannot contain edges")
        return output

    runtime_tensors = (
        node.detach(),
        radial.detach(),
        wigner.detach(),
        target_row_ptr.detach(),
        output,
    )
    reason = _availability_reason(device)
    if reason is not None:
        raise RuntimeError(reason)
    with torch.cuda.device(device):
        compiled = _get_forward_compiled(_compile_key(runtime_tensors, spec=spec))
        stream = torch.cuda.current_stream(device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))
    return output


def run_edge_degree_backward(
    grad_node: torch.Tensor,
    radial: torch.Tensor,
    wigner: torch.Tensor,
    scatter_target: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unique-write radial and compact-Wigner gradients."""
    scatter_target = compact_indices(scatter_target, name="scatter_target")
    geometry = _geometry_from_spec(spec)
    _nodes, edges, device = _validate_common_inputs(
        grad_node,
        radial,
        wigner,
        geometry=geometry,
    )
    _validate_tensor(
        scatter_target,
        name="scatter_target",
        dtype=torch.int32,
        ndim=1,
    )
    if tuple(scatter_target.shape) != (edges,):
        raise ValueError("scatter_target must have shape [edges]")
    if scatter_target.device != device:
        raise ValueError("scatter_target must share the node tensor's CUDA device")
    _validate_alignment(scatter_target, name="scatter_target", alignment=4)

    grad_radial = torch.empty_like(radial)
    # Every compact entry is written by the edge-owning warp.
    grad_wigner = torch.empty_like(wigner)
    if edges == 0:
        return grad_radial, grad_wigner

    runtime_tensors = (
        grad_node.detach(),
        radial.detach(),
        wigner.detach(),
        scatter_target.detach(),
        grad_radial,
        grad_wigner,
    )
    reason = _availability_reason(device)
    if reason is not None:
        raise RuntimeError(reason)
    with torch.cuda.device(device):
        compiled = _get_backward_compiled(_compile_key(runtime_tensors, spec=spec))
        stream = torch.cuda.current_stream(device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))
    return grad_radial, grad_wigner


__all__ = [
    "CUTE_AVAILABLE",
    "run_edge_degree_backward",
    "run_edge_degree_forward",
]
