# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Production UMA-S target aggregation and shared reduced-bias kernels.

Larger registered layouts are routed lazily to the descriptor-tiled
visitor. The node-scale grouped BF16x6 GEMM and compact bias visitor retain the
same public boundary for every supported geometry.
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
from nvalchemi_models.models.uma._kernels.post_reduce_layout import (
    PostReduceLayout,
    make_post_reduce_layout,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, get_uma_spec

_UMA_S_LAYOUT = make_post_reduce_layout(UMA_S)

# Stable UMA-S aliases retained for callers and tests that import these names.
CHANNELS = UMA_S.sphere_channels
ANGULAR_ROWS = UMA_S.full_rows
SOURCE_WIDTH = ANGULAR_ROWS * CHANNELS
WIGNER_WIDTH = UMA_S.compact_wigner_width
AGGREGATE_BLOCKS = _UMA_S_LAYOUT.logical_path_count
AGGREGATE_WIDTH = AGGREGATE_BLOCKS * UMA_S.hidden_channels
CONV2_WIDTHS = UMA_S.conv2_output_widths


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


def _availability_reason(device: torch.device) -> str | None:
    """Report local optional-import failures before shared runtime checks."""
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - Failed optional import records its original exception.
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    return _unavailable_reason(device)


@dataclass(frozen=True, slots=True)
class _DegreeSpec:
    """Compile-time description of one L block in the reordered contraction."""

    degree: int
    output_start: int
    wigner_start: int
    aggregate_start: int
    source_rows: tuple[int, ...]
    q_source_indices: tuple[tuple[int, ...], ...]
    bias_q_column: int

    @property
    def output_rows(self) -> int:
        return 2 * self.degree + 1

    @property
    def contribution_count(self) -> int:
        return sum(len(indices) for indices in self.q_source_indices)

    @property
    def q_contribution_starts(self) -> tuple[int, ...]:
        starts: list[int] = []
        current = 0
        for indices in self.q_source_indices:
            starts.append(current)
            current += len(indices)
        return tuple(starts)


def _make_degree_specs(layout: PostReduceLayout) -> tuple[_DegreeSpec, ...]:
    """Project the public descriptor into the retained compatibility table."""
    return tuple(
        _DegreeSpec(
            degree=degree.degree,
            output_start=degree.output_row_offset,
            wigner_start=degree.wigner_offset,
            aggregate_start=degree.logical_offset,
            source_rows=degree.source_rows,
            q_source_indices=tuple(mapping.source_indices for mapping in degree.q_mappings),
            bias_q_column=degree.bias_q_column,
        )
        for degree in layout.degrees
    )


# Kept for the existing CPU algebra tests; the source of truth is now the
# architecture-neutral descriptor rather than a hand-maintained UMA-S table.
_DEGREE_SPECS = _make_degree_specs(_UMA_S_LAYOUT)


def _validate_specs(
    model_spec: UMASpec,
    layout: PostReduceLayout,
    degree_specs: tuple[_DegreeSpec, ...],
) -> None:
    aggregate_end = 0
    output_end = 0
    for spec in degree_specs:
        if len(spec.q_source_indices) != spec.output_rows:
            raise RuntimeError("one q-source group is required per Wigner column")
        if not 0 <= spec.bias_q_column < spec.output_rows:
            raise RuntimeError("invalid m=0 bias column")
        if spec.aggregate_start != aggregate_end:
            raise RuntimeError("aggregate blocks must be contiguous")
        if spec.output_start != output_end:
            raise RuntimeError("angular output rows must be contiguous")
        aggregate_end += spec.contribution_count * spec.output_rows
        output_end += spec.output_rows
    if aggregate_end != layout.logical_path_count or output_end != model_spec.full_rows:
        raise RuntimeError("the degree table disagrees with PostReduceLayout")


_validate_specs(UMA_S, _UMA_S_LAYOUT, _DEGREE_SPECS)


def _bias_blocks(spec: UMASpec) -> tuple[int, ...]:
    """Map each full L-major output row to its m=0 Conv2 bias block."""
    return tuple(
        degree for degree, row_count in enumerate(spec.degree_row_counts) for _ in range(row_count)
    )


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    spec_cache_key: tuple[int | float, ...]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_AGGREGATE_CACHE: dict[_CompileKey, Any] = {}
_BIAS_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    class _AllDegreeTargetAggregator:
        """Retained one-CTA UMA-S fast path."""

        def __init__(self) -> None:
            self.specs = _DEGREE_SPECS

        @cute.jit
        def __call__(
            self,
            mSource: cute.Tensor,
            mWigner: cute.Tensor,
            mTargetRowPtr: cute.Tensor,
            mAggregates: cute.Tensor,
            mBiasScales: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self.kernel(
                mSource,
                mWigner,
                mTargetRowPtr,
                mAggregates,
                mBiasScales,
            ).launch(
                grid=[mTargetRowPtr.shape[0] - 1, 1, 1],
                block=[CHANNELS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mSource: cute.Tensor,
            mWigner: cute.Tensor,
            mTargetRowPtr: cute.Tensor,
            mAggregates: cute.Tensor,
            mBiasScales: cute.Tensor,
        ) -> None:
            node, _, _ = cute.arch.block_idx()
            channel, _, _ = cute.arch.thread_idx()

            # The flat register layout is the ABI's aggregate-block order.
            accumulators = cute.make_rmem_tensor(
                (AGGREGATE_BLOCKS,),
                cutlass.Float32,
            )
            bias_scales = cute.make_rmem_tensor(
                (ANGULAR_ROWS,),
                cutlass.Float32,
            )
            source_values = cute.make_rmem_tensor(
                (ANGULAR_ROWS,),
                cutlass.Float32,
            )
            accumulators.fill(0.0)
            bias_scales.fill(0.0)

            edge_begin = mTargetRowPtr[(node,)].to(cutlass.Int32)
            edge_end = mTargetRowPtr[(node + 1,)].to(cutlass.Int32)
            for edge_offset in cutlass.range(edge_end - edge_begin, unroll=1):
                edge = edge_begin + edge_offset
                # Cache every activated row once, then reuse it across L=0/1/2.
                for source_row in cutlass.range_constexpr(ANGULAR_ROWS):
                    source_values[source_row] = mSource[(edge, source_row * CHANNELS + channel)]

                # Preserve each degree kernel's output/q/path update order.
                for degree_index in cutlass.range_constexpr(len(self.specs)):
                    spec = self.specs[degree_index]
                    for output_row in cutlass.range_constexpr(spec.output_rows):
                        for q_column in cutlass.range_constexpr(spec.output_rows):
                            wigner_value = mWigner[
                                (
                                    edge,
                                    spec.wigner_start + output_row * spec.output_rows + q_column,
                                )
                            ]
                            bias_row = spec.output_start + output_row
                            if cutlass.const_expr(q_column == spec.bias_q_column):
                                bias_scales[bias_row] += wigner_value
                            contribution_start = spec.q_contribution_starts[q_column]
                            q_sources = spec.q_source_indices[q_column]
                            for path_index in cutlass.range_constexpr(len(q_sources)):
                                aggregate_block = (
                                    spec.aggregate_start
                                    + (contribution_start + path_index) * spec.output_rows
                                    + output_row
                                )
                                source_row = spec.source_rows[q_sources[path_index]]
                                accumulators[aggregate_block] += (
                                    wigner_value * source_values[source_row]
                                )

            for aggregate_block in cutlass.range_constexpr(AGGREGATE_BLOCKS):
                mAggregates[(node, aggregate_block * CHANNELS + channel)] = accumulators[
                    aggregate_block
                ]

            # Every channel computes the same scale, but only one thread stores
            # it.  This avoids a CTA barrier in the edge loop and keeps the
            # intermediate bias state to just [nodes, 9] scalars.
            if channel == 0:
                for output_row in cutlass.range_constexpr(ANGULAR_ROWS):
                    mBiasScales[(node, output_row)] = bias_scales[output_row]

    class _AddReducedBias:
        """Add Wigner-weighted Conv2 m=0 bias to full node rows in place."""

        def __init__(self, spec: UMASpec) -> None:
            self.channels = spec.sphere_channels
            self.full_rows = spec.full_rows
            self.bias_blocks = _bias_blocks(spec)

        @cute.jit
        def __call__(
            self,
            mOutput: cute.Tensor,
            mBiasScales: cute.Tensor,
            mBias: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self.kernel(mOutput, mBiasScales, mBias).launch(
                grid=[mOutput.shape[0], 1, 1],
                block=[self.channels, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mOutput: cute.Tensor,
            mBiasScales: cute.Tensor,
            mBias: cute.Tensor,
        ) -> None:
            node, _, _ = cute.arch.block_idx()
            channel, _, _ = cute.arch.thread_idx()
            for output_row in cutlass.range_constexpr(self.full_rows):
                output_offset = output_row * self.channels + channel
                bias_offset = self.bias_blocks[output_row] * self.channels + channel
                mOutput[(node, output_offset)] += (
                    mBiasScales[(node, output_row)] * mBias[(bias_offset,)]
                )


def _canonical_spec(spec: UMASpec) -> UMASpec:
    """Resolve an exact registered geometry before compiling generated code."""
    if not isinstance(spec, UMASpec):
        raise TypeError("spec must be a UMASpec")
    registered = get_uma_spec(spec.key)
    if registered.cache_key != spec.cache_key:
        raise ValueError(f"spec {spec.key!r} does not match its registered UMA geometry")
    return registered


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
        spec_cache_key=spec.cache_key,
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


def _get_aggregate_compiled(
    key: _CompileKey,
    *,
    spec: UMASpec,
    layout: PostReduceLayout,
) -> Any:
    with _LOCK:
        cached = _AGGREGATE_CACHE.get(key)
        if cached is not None:
            return cached
        if key.spec_cache_key != spec.cache_key:
            raise RuntimeError("aggregation compile key and UMA spec disagree")

        edges = cute.sym_int32()
        nodes = cute.sym_int32()
        boundaries = cute.sym_int32()
        fake_tensors = (
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_activated_width),
                key.layouts[0],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.compact_wigner_width),
                key.layouts[1],
            ),
            _fake_tensor(
                cutlass.Int32,
                (boundaries,),
                key.layouts[2],
                alignment=4,
            ),
            _fake_tensor(
                cutlass.Float32,
                (nodes, layout.logical_path_count * spec.hidden_channels),
                key.layouts[3],
            ),
            _fake_tensor(
                cutlass.Float32,
                (nodes, spec.full_rows),
                key.layouts[4],
            ),
        )
        stream = make_fake_stream(use_tvm_ffi_env_stream=False)
        if spec.cache_key == UMA_S.cache_key:
            kernel = _AllDegreeTargetAggregator()
        else:
            # Larger layouts use the descriptor-tiled production visitor.
            from nvalchemi_models.models.uma._kernels.common.post_reduce_forward_tiled import (
                _TiledTargetAggregator,
            )

            kernel = _TiledTargetAggregator(layout)
        compiled = compile_kernel(
            cute.compile,
            kernel,
            *fake_tensors,
            stream=stream,
            options="--enable-tvm-ffi",
        )
        _AGGREGATE_CACHE[key] = compiled
        return compiled


def _get_bias_compiled(key: _CompileKey, *, spec: UMASpec) -> Any:
    with _LOCK:
        cached = _BIAS_CACHE.get(key)
        if cached is not None:
            return cached
        if key.spec_cache_key != spec.cache_key:
            raise RuntimeError("bias compile key and UMA spec disagree")

        nodes = cute.sym_int32()
        fake_tensors = (
            _fake_tensor(
                cutlass.Float32,
                (nodes, spec.full_rows * spec.sphere_channels),
                key.layouts[0],
            ),
            _fake_tensor(
                cutlass.Float32,
                (nodes, spec.full_rows),
                key.layouts[1],
            ),
            _fake_tensor(
                cutlass.Float32,
                (spec.conv2_output_widths[0],),
                key.layouts[2],
            ),
        )
        compiled = compile_kernel(
            cute.compile,
            _AddReducedBias(spec),
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        _BIAS_CACHE[key] = compiled
        return compiled


def _validate_alignment(tensor: torch.Tensor, *, name: str, alignment: int) -> None:
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} storage must be {alignment}-byte aligned")


def run_target_aggregation(
    source: torch.Tensor,
    wigner: torch.Tensor,
    target_row_ptr: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build spec-derived node-scale GEMM inputs and reduced bias scales."""
    target_row_ptr = compact_indices(target_row_ptr, name="target_row_ptr")
    spec = _canonical_spec(spec)
    layout = make_post_reduce_layout(spec)
    _validate_tensor(source, name="source", dtype=torch.float32, ndim=2)
    _validate_tensor(wigner, name="wigner", dtype=torch.float32, ndim=2)
    _validate_tensor(
        target_row_ptr,
        name="target_row_ptr",
        dtype=torch.int32,
        ndim=1,
    )
    edges = int(source.shape[0])
    expected_shapes = (
        ("source", source, (edges, spec.conv1_activated_width)),
        ("wigner", wigner, (edges, spec.compact_wigner_width)),
    )
    for name, tensor, expected in expected_shapes:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {list(expected)}")
    if target_row_ptr.numel() == 0:
        raise ValueError("target_row_ptr must contain at least one boundary")
    if any(tensor.device != source.device for tensor in (wigner, target_row_ptr)):
        raise ValueError("all aggregation tensors must share one CUDA device")
    for name, tensor, alignment in (
        ("source", source, _ALIGNMENT),
        ("wigner", wigner, _ALIGNMENT),
        ("target_row_ptr", target_row_ptr, 8),
    ):
        _validate_alignment(tensor, name=name, alignment=alignment)

    nodes = int(target_row_ptr.shape[0]) - 1
    aggregate_width = layout.logical_path_count * spec.hidden_channels
    aggregates = torch.empty(
        (nodes, aggregate_width),
        dtype=torch.float32,
        device=source.device,
    )
    bias_scales = torch.empty(
        (nodes, spec.full_rows),
        dtype=torch.float32,
        device=source.device,
    )
    if nodes == 0:
        if edges != 0:
            raise ValueError("a zero-node segment descriptor cannot contain edges")
        return aggregates, bias_scales

    runtime_tensors = (
        source.detach(),
        wigner.detach(),
        target_row_ptr.detach(),
        aggregates,
        bias_scales,
    )
    reason = _availability_reason(source.device)
    if reason is not None:
        raise RuntimeError(reason)
    with torch.cuda.device(source.device):
        key = _compile_key(runtime_tensors, spec=spec)
        compiled = _get_aggregate_compiled(key, spec=spec, layout=layout)
        stream = torch.cuda.current_stream(source.device)
        cuda_stream = CUstream(stream.cuda_stream)
        compiled(*runtime_tensors, cuda_stream)
    return aggregates, bias_scales


def add_reduced_bias_(
    output: torch.Tensor,
    bias_scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
) -> torch.Tensor:
    """Apply conv2's Wigner-weighted m=0 bias to a node output in place."""
    spec = _canonical_spec(spec)
    _validate_tensor(output, name="output", dtype=torch.float32, ndim=2)
    _validate_tensor(
        bias_scales,
        name="bias_scales",
        dtype=torch.float32,
        ndim=2,
    )
    _validate_tensor(bias, name="bias", dtype=torch.float32, ndim=1)
    nodes = int(output.shape[0])
    expected_shapes = (
        (
            "output",
            output,
            (nodes, spec.full_rows * spec.sphere_channels),
        ),
        ("bias_scales", bias_scales, (nodes, spec.full_rows)),
        ("bias", bias, (spec.conv2_output_widths[0],)),
    )
    for name, tensor, expected in expected_shapes:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {list(expected)}")
        if tensor.device != output.device:
            raise ValueError("all bias-add tensors must share one CUDA device")
        _validate_alignment(tensor, name=name, alignment=_ALIGNMENT)
    if nodes == 0:
        return output

    runtime_tensors = (output, bias_scales.detach(), bias.detach())
    reason = _availability_reason(output.device)
    if reason is not None:
        raise RuntimeError(reason)
    with torch.cuda.device(output.device):
        key = _compile_key(runtime_tensors, spec=spec)
        compiled = _get_bias_compiled(key, spec=spec)
        stream = torch.cuda.current_stream(output.device)
        compiled(*runtime_tensors, CUstream(stream.cuda_stream))
    return output


__all__ = [
    "AGGREGATE_BLOCKS",
    "AGGREGATE_WIDTH",
    "ANGULAR_ROWS",
    "CHANNELS",
    "SOURCE_WIDTH",
    "add_reduced_bias_",
    "run_target_aggregation",
]
