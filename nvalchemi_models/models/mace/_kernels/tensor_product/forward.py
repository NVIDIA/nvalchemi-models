# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict-FP32 receiver-owned CuTe forward for canonical MACE descriptors.

Each CTA owns one receiver and one disjoint output band.  Simple-L3 has one
16-output band; mixed-L3 preserves its qualified two-band split.  The
descriptor's 96 or 128 threads own independent channels, so a receiver CSR
gives deterministic FP32 accumulation without global atomics.  Runtime node,
edge, and pair extents are symbolic; only the canonical algebra/channel
descriptor and tensor layouts enter a compilation key.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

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
from nvalchemi_models.models.mace._kernels._validation import _validate_mace_address_ranges

if TYPE_CHECKING:
    from .specs import InteractionForwardSpec, PathBand, ProductGroup

_SH_PARITY = (1, -1, -1, -1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1)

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
    descriptor: tuple[Any, ...]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


def _group_signature(group: ProductGroup) -> tuple[Any, ...]:
    return (
        group.weight,
        group.node,
        tuple(
            (path.weight, path.node, path.edge, path.output, path.coefficient)
            for path in group.paths
        ),
    )


def _band_signature(band: PathBand) -> tuple[Any, ...]:
    return (
        band.index,
        band.output_start,
        band.output_stop,
        band.weight_start,
        band.weight_stop,
        tuple(_group_signature(group) for group in band.product_groups),
    )


def _descriptor_signature(spec: InteractionForwardSpec) -> tuple[Any, ...]:
    return (
        spec.descriptor,
        spec.algebra,
        spec.channels,
        spec.threads,
        spec.weight_segments,
        spec.node_segments,
        spec.edge_segments,
        spec.output_segments,
        tuple(_band_signature(band) for band in spec.bands),
    )


def _validate_interaction_spec(spec: InteractionForwardSpec) -> None:
    from .specs import InteractionForwardSpec, forward_spec_for_descriptor

    if not isinstance(spec, InteractionForwardSpec):
        raise TypeError("interaction_spec must be an InteractionForwardSpec")
    try:
        expected = forward_spec_for_descriptor(spec.descriptor, spec.channels)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("interaction_spec must select a canonical descriptor") from error
    # The canonical immutable objects are validated once while plan.py builds
    # them.  This identity path removes the old per-launch walk over every
    # scalar path.  Equality preserves acceptance of an exact copied I1 spec.
    if spec is not expected and spec != expected:
        raise ValueError(f"interaction_spec is not canonical descriptor {spec.descriptor}")


if CUTE_AVAILABLE:

    class _ReceiverOwnedForward:
        """Receiver-owned scalar-path contraction for one fixed interaction."""

        def __init__(self, spec: InteractionForwardSpec, pair_features: bool = False) -> None:
            self.spec = spec
            self.pair_features = pair_features
            self.band0 = spec.bands[0]
            # CuTe specializes the operation object.  Keeping this attribute
            # present lets the exact mixed-L3 implementation below stay
            # byte-for-byte structurally unchanged.
            self.band1 = spec.bands[-1]

        @cute.jit
        def __call__(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mEdge: cute.Tensor,
            mSender: cute.Tensor,
            mDirectedToPair: cute.Tensor,
            mRowPtr: cute.Tensor,
            mEdgeIds: cute.Tensor,
            mOutput: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self.kernel(
                mWeight,
                mNode,
                mEdge,
                mSender,
                mDirectedToPair,
                mRowPtr,
                mEdgeIds,
                mOutput,
            ).launch(
                grid=[mRowPtr.shape[0] - 1, len(self.spec.bands), 1],
                block=[self.spec.threads, 1, 1],
                stream=stream,
            )

        @cute.jit
        def _run_simple(
            self,
            node: cutlass.Int32,
            channel: cutlass.Int32,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mEdge: cute.Tensor,
            mSender: cute.Tensor,
            mDirectedToPair: cute.Tensor,
            mRowPtr: cute.Tensor,
            mEdgeIds: cute.Tensor,
            mOutput: cute.Tensor,
        ) -> None:
            """Evaluate the one-band 4x1x16 -> 16 simple-L3 path set."""
            band = self.band0
            accumulators = cute.make_rmem_tensor(
                cute.make_layout((band.output_stop - band.output_start,)),
                cutlass.Float32,
            )
            radial_values = cute.make_rmem_tensor(
                cute.make_layout((band.weight_stop - band.weight_start,)),
                cutlass.Float32,
            )
            edge_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.edge_segments,)),
                cutlass.Float32,
            )
            accumulators.fill(0.0)
            edge_begin = mRowPtr[(node,)].to(cutlass.Int32)
            edge_end = mRowPtr[(node + 1,)].to(cutlass.Int32)
            for edge_offset in cutlass.range(edge_end - edge_begin, unroll=1):
                edge = mEdgeIds[(edge_begin + edge_offset,)].to(cutlass.Int32)
                source = mSender[(edge,)].to(cutlass.Int32)
                pair = mDirectedToPair[(edge,)].to(cutlass.Int32)
                for weight_index in cutlass.range_constexpr(band.weight_stop - band.weight_start):
                    radial_values[weight_index] = mWeight[
                        (
                            pair,
                            (band.weight_start + weight_index) * self.spec.channels + channel,
                        )
                    ]
                node_value = mNode[(source, channel)]
                for edge_index in cutlass.range_constexpr(self.spec.edge_segments):
                    feature_row = pair if cutlass.const_expr(self.pair_features) else edge
                    edge_value = mEdge[(feature_row, edge_index)]
                    if cutlass.const_expr(self.pair_features and _SH_PARITY[edge_index] < 0):
                        if edge >= mEdge.shape[0]:
                            edge_value = -edge_value
                    edge_values[edge_index] = edge_value
                for group_index in cutlass.range_constexpr(len(band.product_groups)):
                    group = band.product_groups[group_index]
                    product = radial_values[group.weight - band.weight_start] * node_value
                    for path_index in cutlass.range_constexpr(len(group.paths)):
                        path = group.paths[path_index]
                        accumulators[path.output - band.output_start] += (
                            product * edge_values[path.edge] * cutlass.Float32(path.coefficient)
                        )
            for output_index in cutlass.range_constexpr(band.output_stop - band.output_start):
                mOutput[
                    (node, (band.output_start + output_index) * self.spec.channels + channel)
                ] = accumulators[output_index]

        @cute.jit
        def _run_band0(
            self,
            node: cutlass.Int32,
            channel: cutlass.Int32,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mEdge: cute.Tensor,
            mSender: cute.Tensor,
            mDirectedToPair: cute.Tensor,
            mRowPtr: cute.Tensor,
            mEdgeIds: cute.Tensor,
            mOutput: cute.Tensor,
        ) -> None:
            band = self.band0
            accumulators = cute.make_rmem_tensor(
                cute.make_layout((band.output_stop - band.output_start,)),
                cutlass.Float32,
            )
            radial_values = cute.make_rmem_tensor(
                cute.make_layout((band.weight_stop - band.weight_start,)),
                cutlass.Float32,
            )
            node_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.node_segments,)),
                cutlass.Float32,
            )
            edge_values = cute.make_rmem_tensor(cute.make_layout((9,)), cutlass.Float32)
            accumulators.fill(0.0)
            edge_begin = mRowPtr[(node,)].to(cutlass.Int32)
            edge_end = mRowPtr[(node + 1,)].to(cutlass.Int32)
            for edge_offset in cutlass.range(edge_end - edge_begin, unroll=1):
                edge = mEdgeIds[(edge_begin + edge_offset,)].to(cutlass.Int32)
                source = mSender[(edge,)].to(cutlass.Int32)
                pair = mDirectedToPair[(edge,)].to(cutlass.Int32)
                for weight_index in cutlass.range_constexpr(band.weight_stop - band.weight_start):
                    radial_values[weight_index] = mWeight[
                        (
                            pair,
                            (band.weight_start + weight_index) * self.spec.channels + channel,
                        )
                    ]
                for node_index in cutlass.range_constexpr(self.spec.node_segments):
                    node_values[node_index] = mNode[
                        (source, node_index * self.spec.channels + channel)
                    ]
                for edge_index in cutlass.range_constexpr(9):
                    feature_row = pair if cutlass.const_expr(self.pair_features) else edge
                    edge_value = mEdge[(feature_row, edge_index)]
                    if cutlass.const_expr(self.pair_features and _SH_PARITY[edge_index] < 0):
                        if edge >= mEdge.shape[0]:
                            edge_value = -edge_value
                    edge_values[edge_index] = edge_value
                for group_index in cutlass.range_constexpr(len(band.product_groups)):
                    group = band.product_groups[group_index]
                    product = (
                        radial_values[group.weight - band.weight_start] * node_values[group.node]
                    )
                    for path_index in cutlass.range_constexpr(len(group.paths)):
                        path = group.paths[path_index]
                        accumulators[path.output - band.output_start] += (
                            product * edge_values[path.edge] * cutlass.Float32(path.coefficient)
                        )
            for output_index in cutlass.range_constexpr(band.output_stop - band.output_start):
                mOutput[
                    (node, (band.output_start + output_index) * self.spec.channels + channel)
                ] = accumulators[output_index]

        @cute.jit
        def _run_band1(
            self,
            node: cutlass.Int32,
            channel: cutlass.Int32,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mEdge: cute.Tensor,
            mSender: cute.Tensor,
            mDirectedToPair: cute.Tensor,
            mRowPtr: cute.Tensor,
            mEdgeIds: cute.Tensor,
            mOutput: cute.Tensor,
        ) -> None:
            band = self.band1
            accumulators = cute.make_rmem_tensor(
                cute.make_layout((band.output_stop - band.output_start,)),
                cutlass.Float32,
            )
            radial_values = cute.make_rmem_tensor(
                cute.make_layout((band.weight_stop - band.weight_start,)),
                cutlass.Float32,
            )
            node_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.node_segments,)),
                cutlass.Float32,
            )
            edge_values = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
            accumulators.fill(0.0)
            edge_begin = mRowPtr[(node,)].to(cutlass.Int32)
            edge_end = mRowPtr[(node + 1,)].to(cutlass.Int32)
            for edge_offset in cutlass.range(edge_end - edge_begin, unroll=1):
                edge = mEdgeIds[(edge_begin + edge_offset,)].to(cutlass.Int32)
                source = mSender[(edge,)].to(cutlass.Int32)
                pair = mDirectedToPair[(edge,)].to(cutlass.Int32)
                for weight_index in cutlass.range_constexpr(band.weight_stop - band.weight_start):
                    radial_values[weight_index] = mWeight[
                        (
                            pair,
                            (band.weight_start + weight_index) * self.spec.channels + channel,
                        )
                    ]
                for node_index in cutlass.range_constexpr(self.spec.node_segments):
                    node_values[node_index] = mNode[
                        (source, node_index * self.spec.channels + channel)
                    ]
                for edge_index in cutlass.range_constexpr(12):
                    feature_index = edge_index + 4
                    feature_row = pair if cutlass.const_expr(self.pair_features) else edge
                    edge_value = mEdge[(feature_row, feature_index)]
                    if cutlass.const_expr(self.pair_features and _SH_PARITY[feature_index] < 0):
                        if edge >= mEdge.shape[0]:
                            edge_value = -edge_value
                    edge_values[edge_index] = edge_value
                for group_index in cutlass.range_constexpr(len(band.product_groups)):
                    group = band.product_groups[group_index]
                    product = (
                        radial_values[group.weight - band.weight_start] * node_values[group.node]
                    )
                    for path_index in cutlass.range_constexpr(len(group.paths)):
                        path = group.paths[path_index]
                        accumulators[path.output - band.output_start] += (
                            product * edge_values[path.edge - 4] * cutlass.Float32(path.coefficient)
                        )
            for output_index in cutlass.range_constexpr(band.output_stop - band.output_start):
                mOutput[
                    (node, (band.output_start + output_index) * self.spec.channels + channel)
                ] = accumulators[output_index]

        @cute.kernel
        def kernel(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mEdge: cute.Tensor,
            mSender: cute.Tensor,
            mDirectedToPair: cute.Tensor,
            mRowPtr: cute.Tensor,
            mEdgeIds: cute.Tensor,
            mOutput: cute.Tensor,
        ) -> None:
            node, band, _ = cute.arch.block_idx()
            channel, _, _ = cute.arch.thread_idx()
            if cutlass.const_expr(len(self.spec.bands) == 1):
                self._run_simple(
                    node,
                    channel,
                    mWeight,
                    mNode,
                    mEdge,
                    mSender,
                    mDirectedToPair,
                    mRowPtr,
                    mEdgeIds,
                    mOutput,
                )
            else:
                if band == 0:
                    self._run_band0(
                        node,
                        channel,
                        mWeight,
                        mNode,
                        mEdge,
                        mSender,
                        mDirectedToPair,
                        mRowPtr,
                        mEdgeIds,
                        mOutput,
                    )
                else:
                    self._run_band1(
                        node,
                        channel,
                        mWeight,
                        mNode,
                        mEdge,
                        mSender,
                        mDirectedToPair,
                        mRowPtr,
                        mEdgeIds,
                        mOutput,
                    )


def _compile_key(
    tensors: tuple[torch.Tensor, ...],
    interaction_spec: InteractionForwardSpec,
    pair_features: bool,
) -> _CompileKey:
    device_index = tensors[0].device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _CompileKey(
        device_index=device_index,
        architecture=torch.cuda.get_device_capability(device_index),
        descriptor=(*_descriptor_signature(interaction_spec), pair_features),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    from .specs import forward_spec_for_descriptor

    interaction_spec = forward_spec_for_descriptor(key.descriptor[0], key.descriptor[2])
    nodes = cute.sym_int32()
    edges = cute.sym_int32()
    pairs = cute.sym_int32()
    row_boundaries = cute.sym_int32()
    pair_features = bool(key.descriptor[-1])
    fake_tensors = (
        make_fake_tensor(
            cutlass.Float32,
            (pairs, interaction_spec.weight_width),
            key.layouts[0],
            assumed_align=_ALIGNMENT,
        ),
        make_fake_tensor(
            cutlass.Float32,
            (nodes, interaction_spec.node_width),
            key.layouts[1],
            assumed_align=_ALIGNMENT,
        ),
        make_fake_tensor(
            cutlass.Float32,
            (
                pairs if pair_features else edges,
                interaction_spec.edge_width,
            ),
            key.layouts[2],
            assumed_align=_ALIGNMENT,
        ),
        make_fake_tensor(
            cutlass.Int32,
            (edges,),
            key.layouts[3],
            assumed_align=4,
        ),
        make_fake_tensor(
            cutlass.Int32,
            (edges,),
            key.layouts[4],
            assumed_align=4,
        ),
        make_fake_tensor(
            cutlass.Int32,
            (row_boundaries,),
            key.layouts[5],
            assumed_align=4,
        ),
        make_fake_tensor(
            cutlass.Int32,
            (edges,),
            key.layouts[6],
            assumed_align=4,
        ),
        make_fake_tensor(
            cutlass.Float32,
            (nodes, interaction_spec.output_width),
            key.layouts[7],
            assumed_align=_ALIGNMENT,
        ),
    )
    compiled = compile_kernel(
        cute.compile,
        _ReceiverOwnedForward(interaction_spec, pair_features),
        *fake_tensors,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def _validate_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    ndim: int,
    alignment: int,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device.type != "cuda" or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a CUDA {dtype} tensor")
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.requires_grad:
        raise ValueError(f"{name} must be detached")
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} storage must be {alignment}-byte aligned")


def _validate_inputs(
    pair_weights: torch.Tensor,
    node_features: torch.Tensor,
    edge_features: torch.Tensor,
    sender: torch.Tensor,
    directed_to_pair: torch.Tensor,
    row_ptr: torch.Tensor,
    edge_ids: torch.Tensor,
    output: torch.Tensor,
    interaction_spec: InteractionForwardSpec,
    pair_features: bool,
) -> tuple[int, torch.device]:
    for name, tensor in (
        ("pair_weights", pair_weights),
        ("node_features", node_features),
        ("edge_features", edge_features),
        ("output", output),
    ):
        _validate_tensor(
            tensor,
            name=name,
            dtype=torch.float32,
            ndim=2,
            alignment=_ALIGNMENT,
        )
    for name, tensor in (
        ("sender", sender),
        ("directed_to_pair", directed_to_pair),
        ("row_ptr", row_ptr),
        ("edge_ids", edge_ids),
    ):
        _validate_tensor(tensor, name=name, dtype=torch.int32, ndim=1, alignment=4)
    device = pair_weights.device
    if any(
        tensor.device != device
        for tensor in (
            node_features,
            edge_features,
            sender,
            directed_to_pair,
            row_ptr,
            edge_ids,
            output,
        )
    ):
        raise ValueError("all receiver-owned forward tensors must share one CUDA device")

    pair_count = int(pair_weights.shape[0])
    node_count = int(node_features.shape[0])
    feature_count = int(edge_features.shape[0])
    edge_count = int(sender.shape[0])
    expected_feature_count = pair_count if pair_features else edge_count
    expected_shapes = (
        ("pair_weights", pair_weights, (pair_count, interaction_spec.weight_width)),
        ("node_features", node_features, (node_count, interaction_spec.node_width)),
        (
            "edge_features",
            edge_features,
            (expected_feature_count, interaction_spec.edge_width),
        ),
        ("sender", sender, (edge_count,)),
        ("directed_to_pair", directed_to_pair, (edge_count,)),
        ("row_ptr", row_ptr, (node_count + 1,)),
        ("edge_ids", edge_ids, (edge_count,)),
        ("output", output, (node_count, interaction_spec.output_width)),
    )
    for name, tensor, expected in expected_shapes:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}")
    if edge_count != 2 * pair_count:
        raise ValueError("directed edges must contain exactly two rows per pair")
    if max(pair_count, node_count, edge_count, feature_count) > _INT32_MAX:
        raise ValueError("receiver-owned forward extents exceed the int32 range")
    _validate_mace_address_ranges(
        spec=interaction_spec,
        node_count=node_count,
        pair_count=pair_count,
        edge_count=edge_count,
        pair_features=pair_features,
        row_pointer_count=int(row_ptr.shape[0]),
    )
    return node_count, device


def run_receiver_owned_forward(
    pair_weights: torch.Tensor,
    node_features: torch.Tensor,
    edge_features: torch.Tensor,
    sender: torch.Tensor,
    directed_to_pair: torch.Tensor,
    row_ptr: torch.Tensor,
    edge_ids: torch.Tensor,
    *,
    interaction_spec: InteractionForwardSpec,
    output: torch.Tensor | None = None,
    pair_features: bool = False,
) -> torch.Tensor:
    """Run one exact-row strict-FP32 receiver-owned forward contraction."""
    _validate_interaction_spec(interaction_spec)
    if output is None:
        _validate_mace_address_ranges(
            spec=interaction_spec,
            node_count=int(node_features.shape[0]),
            pair_count=int(pair_weights.shape[0]),
            edge_count=int(sender.shape[0]),
            pair_features=pair_features,
            row_pointer_count=int(row_ptr.shape[0]),
        )
        output = torch.empty(
            (node_features.shape[0], interaction_spec.output_width),
            dtype=torch.float32,
            device=node_features.device,
        )
    runtime_tensors = (
        pair_weights,
        node_features,
        edge_features,
        sender,
        directed_to_pair,
        row_ptr,
        edge_ids,
        output,
    )
    node_count, device = _validate_inputs(
        *runtime_tensors,
        interaction_spec,
        pair_features,
    )
    if node_count == 0:
        return output
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - import-failure invariant
        raise RuntimeError(
            f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
        )
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((8, 0), (9, 0)):
        raise RuntimeError("the receiver-owned MACE forward requires exact SM80 or SM90")
    key = _compile_key(runtime_tensors, interaction_spec, pair_features)
    with torch.cuda.device(device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(device)
        compiled(*runtime_tensors, CUstream(stream))
    return output


__all__ = (
    "CUTE_AVAILABLE",
    "run_receiver_owned_forward",
)
