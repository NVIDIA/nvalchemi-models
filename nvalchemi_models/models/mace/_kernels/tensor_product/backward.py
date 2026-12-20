# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python CuTe dNode+dSH VJP for canonical MACE descriptors.

Each directed edge owns exactly one 32-thread CTA.  A lane visits channels
``lane + group * 32`` over three or four channel groups, accumulates node
derivatives for that channel, and adds them directly to the source node with
relaxed GPU atomics.  The same lane accumulates 16 SH derivatives across its
three or four channels; a warp sum then gives each directed SH row one unique
writer.

There is no source CSR, reciprocal-edge table, padded capacity, static graph,
or topology-dependent compilation key.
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
from nvalchemi_models._kernels.fastf32.validation import TENSOR_ALIGNMENT as _ALIGNMENT
from nvalchemi_models.models.mace._kernels._validation import _validate_mace_address_ranges

from .specs import EdgeOwnedVJPSpec, vjp_spec_for_descriptor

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
_PAIR_CACHE: dict[_CompileKey, Any] = {}


def _descriptor_signature(spec: EdgeOwnedVJPSpec) -> tuple[Any, ...]:
    return (
        spec.descriptor,
        spec.algebra,
        spec.channels,
        spec.threads,
        spec.channel_groups,
        spec.weight_segments,
        spec.node_segments,
        spec.edge_segments,
        spec.output_segments,
        tuple(
            (
                run.weight,
                run.outputs,
                run.output_slots,
                tuple(
                    (path.weight, path.node, path.edge, path.output, path.coefficient)
                    for path in run.paths
                ),
            )
            for run in spec.weight_runs
        ),
    )


if CUTE_AVAILABLE:

    class _EdgeOwnedNodeEdgeVJP:
        """One warp per directed edge; direct dNode atomics and owned dSH."""

        def __init__(self, spec: EdgeOwnedVJPSpec) -> None:
            self.spec = spec

        @cute.jit
        def __call__(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mEdge: cute.Tensor,
            mGradOutput: cute.Tensor,
            mSender: cute.Tensor,
            mReceiver: cute.Tensor,
            mDirectedToPair: cute.Tensor,
            mGradNode: cute.Tensor,
            mGradEdge: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self.kernel(
                mWeight,
                mNode,
                mEdge,
                mGradOutput,
                mSender,
                mReceiver,
                mDirectedToPair,
                mGradNode,
                mGradEdge,
            ).launch(
                grid=[mEdge.shape[0], 1, 1],
                block=[self.spec.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mEdge: cute.Tensor,
            mGradOutput: cute.Tensor,
            mSender: cute.Tensor,
            mReceiver: cute.Tensor,
            mDirectedToPair: cute.Tensor,
            mGradNode: cute.Tensor,
            mGradEdge: cute.Tensor,
        ) -> None:
            lane, _, _ = cute.arch.thread_idx()
            edge_row, _, _ = cute.arch.block_idx()
            source = mSender[(edge_row,)].to(cutlass.Int32)
            receiver = mReceiver[(edge_row,)].to(cutlass.Int32)
            pair = mDirectedToPair[(edge_row,)].to(cutlass.Int32)

            edge_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.edge_segments,)),
                cutlass.Float32,
            )
            grad_edge_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.edge_segments,)),
                cutlass.Float32,
            )
            node_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.node_segments,)),
                cutlass.Float32,
            )
            grad_node_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.node_segments,)),
                cutlass.Float32,
            )
            weight_grad_products = cute.make_rmem_tensor(
                cute.make_layout((self.spec.maximum_products_per_run,)),
                cutlass.Float32,
            )

            for edge_segment in cutlass.range_constexpr(self.spec.edge_segments):
                edge_values[edge_segment] = mEdge[(edge_row, edge_segment)]
            grad_edge_values.fill(0.0)

            # Keep this as one small runtime loop. Each unrolled node segment
            # gives one static dNode reduction site, executed for three or four
            # descriptor-selected channel groups.
            for channel_group in cutlass.range(self.spec.channel_groups, unroll=1):
                channel = lane + channel_group * self.spec.threads
                for node_segment in cutlass.range_constexpr(self.spec.node_segments):
                    node_values[node_segment] = mNode[
                        (source, node_segment * self.spec.channels + channel)
                    ]
                grad_node_values.fill(0.0)

                for run_index in cutlass.range_constexpr(len(self.spec.weight_runs)):
                    run = self.spec.weight_runs[run_index]
                    radial = mWeight[(pair, run.weight * self.spec.channels + channel)]
                    for output_slot in cutlass.range_constexpr(len(run.outputs)):
                        weight_grad_products[output_slot] = (
                            radial
                            * mGradOutput[
                                (receiver, run.outputs[output_slot] * self.spec.channels + channel)
                            ]
                        )
                    for path_index in cutlass.range_constexpr(len(run.paths)):
                        path = run.paths[path_index]
                        channel_factor = weight_grad_products[
                            run.output_slots[path_index]
                        ] * cutlass.Float32(path.coefficient)
                        grad_node_values[path.node] += channel_factor * edge_values[path.edge]
                        grad_edge_values[path.edge] += channel_factor * node_values[path.node]

                node_row_base = source * self.spec.node_width + channel
                for node_segment in cutlass.range_constexpr(self.spec.node_segments):
                    cute.arch.atomic_add(
                        mGradNode.iterator + node_row_base + node_segment * self.spec.channels,
                        grad_node_values[node_segment],
                        sem="relaxed",
                        scope="gpu",
                    )

            # Every edge owns its dSH row, so only the channel dimension needs
            # reduction.  Lane zero is the sole global writer for all 16 values.
            for edge_segment in cutlass.range_constexpr(self.spec.edge_segments):
                reduced = cute.arch.warp_reduction_sum(
                    grad_edge_values[edge_segment],
                    threads_in_group=self.spec.threads,
                )
                if lane == 0:
                    mGradEdge[(edge_row, edge_segment)] = reduced

    class _PairOwnedNodeEdgeVJP:
        """One warp per physical pair; combine both directed SH adjoints."""

        def __init__(self, spec: EdgeOwnedVJPSpec) -> None:
            self.spec = spec

        @cute.jit
        def edge_only(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mPairEdge: cute.Tensor,
            mGradOutput: cute.Tensor,
            mSender: cute.Tensor,
            mReceiver: cute.Tensor,
            mGradPairEdge: cute.Tensor,
            stream: CUstream,
        ) -> None:
            """Specialize away dNode for frozen species features."""
            self(
                mWeight,
                mNode,
                mPairEdge,
                mGradOutput,
                mSender,
                mReceiver,
                None,
                mGradPairEdge,
                stream,
            )

        @cute.jit
        def __call__(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mPairEdge: cute.Tensor,
            mGradOutput: cute.Tensor,
            mSender: cute.Tensor,
            mReceiver: cute.Tensor,
            mGradNode: cute.Tensor | None,
            mGradPairEdge: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self.kernel(
                mWeight,
                mNode,
                mPairEdge,
                mGradOutput,
                mSender,
                mReceiver,
                mGradNode,
                mGradPairEdge,
            ).launch(
                grid=[mPairEdge.shape[0], 1, 1],
                block=[self.spec.threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mPairEdge: cute.Tensor,
            mGradOutput: cute.Tensor,
            mSender: cute.Tensor,
            mReceiver: cute.Tensor,
            mGradNode: cute.Tensor | None,
            mGradPairEdge: cute.Tensor,
        ) -> None:
            lane, _, _ = cute.arch.thread_idx()
            pair, _, _ = cute.arch.block_idx()

            pair_edge_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.edge_segments,)),
                cutlass.Float32,
            )
            grad_pair_edge_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.edge_segments,)),
                cutlass.Float32,
            )
            node_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.node_segments,)),
                cutlass.Float32,
            )
            grad_node_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.node_segments,)),
                cutlass.Float32,
            )
            weight_grad_products = cute.make_rmem_tensor(
                cute.make_layout((self.spec.maximum_products_per_run,)),
                cutlass.Float32,
            )

            if cutlass.const_expr(mGradNode is not None):
                for edge_segment in cutlass.range_constexpr(self.spec.edge_segments):
                    pair_edge_values[edge_segment] = mPairEdge[(pair, edge_segment)]
            grad_pair_edge_values.fill(0.0)

            for pair_side in cutlass.range_constexpr(2):
                edge_row = pair + pair_side * mPairEdge.shape[0]
                source = mSender[(edge_row,)].to(cutlass.Int32)
                receiver = mReceiver[(edge_row,)].to(cutlass.Int32)
                for channel_group in cutlass.range(self.spec.channel_groups, unroll=1):
                    channel = lane + channel_group * self.spec.threads
                    for node_segment in cutlass.range_constexpr(self.spec.node_segments):
                        node_values[node_segment] = mNode[
                            (source, node_segment * self.spec.channels + channel)
                        ]
                    if cutlass.const_expr(mGradNode is not None):
                        grad_node_values.fill(0.0)

                    for run_index in cutlass.range_constexpr(len(self.spec.weight_runs)):
                        run = self.spec.weight_runs[run_index]
                        radial = mWeight[(pair, run.weight * self.spec.channels + channel)]
                        for output_slot in cutlass.range_constexpr(len(run.outputs)):
                            weight_grad_products[output_slot] = (
                                radial
                                * mGradOutput[
                                    (
                                        receiver,
                                        run.outputs[output_slot] * self.spec.channels + channel,
                                    )
                                ]
                            )
                        for path_index in cutlass.range_constexpr(len(run.paths)):
                            path = run.paths[path_index]
                            channel_factor = weight_grad_products[
                                run.output_slots[path_index]
                            ] * cutlass.Float32(path.coefficient)
                            if cutlass.const_expr(mGradNode is not None):
                                edge_value = pair_edge_values[path.edge]
                                if cutlass.const_expr(_SH_PARITY[path.edge] < 0):
                                    if pair_side == 1:
                                        edge_value = -edge_value
                                grad_node_values[path.node] += channel_factor * edge_value
                            pair_edge_factor = channel_factor * node_values[path.node]
                            if cutlass.const_expr(_SH_PARITY[path.edge] < 0):
                                if pair_side == 1:
                                    pair_edge_factor = -pair_edge_factor
                            grad_pair_edge_values[path.edge] += pair_edge_factor

                    if cutlass.const_expr(mGradNode is not None):
                        node_row_base = source * self.spec.node_width + channel
                        for node_segment in cutlass.range_constexpr(self.spec.node_segments):
                            cute.arch.atomic_add(
                                mGradNode.iterator
                                + node_row_base
                                + node_segment * self.spec.channels,
                                grad_node_values[node_segment],
                                sem="relaxed",
                                scope="gpu",
                            )

            for edge_segment in cutlass.range_constexpr(self.spec.edge_segments):
                reduced = cute.arch.warp_reduction_sum(
                    grad_pair_edge_values[edge_segment],
                    threads_in_group=self.spec.threads,
                )
                if lane == 0:
                    mGradPairEdge[(pair, edge_segment)] = reduced


def _compile_key(tensors: tuple[torch.Tensor, ...], spec: EdgeOwnedVJPSpec) -> _CompileKey:
    device_index = tensors[0].device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _CompileKey(
        device_index=device_index,
        architecture=torch.cuda.get_device_capability(device_index),
        descriptor=_descriptor_signature(spec),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    spec = vjp_spec_for_descriptor(key.descriptor[0], key.descriptor[2])
    dynamic_nodes = cute.sym_int32()
    dynamic_edges = cute.sym_int32()
    dynamic_pairs = cute.sym_int32()
    fake_weight = make_fake_tensor(
        cutlass.Float32,
        (dynamic_pairs, spec.weight_width),
        key.layouts[0],
        assumed_align=_ALIGNMENT,
    )
    fake_node = make_fake_tensor(
        cutlass.Float32,
        (dynamic_nodes, spec.node_width),
        key.layouts[1],
        assumed_align=_ALIGNMENT,
    )
    fake_edge = make_fake_tensor(
        cutlass.Float32,
        (dynamic_edges, spec.edge_width),
        key.layouts[2],
        assumed_align=_ALIGNMENT,
    )
    fake_grad_output = make_fake_tensor(
        cutlass.Float32,
        (dynamic_nodes, spec.output_width),
        key.layouts[3],
        assumed_align=_ALIGNMENT,
    )
    fake_sender = make_fake_tensor(
        cutlass.Int32,
        (dynamic_edges,),
        key.layouts[4],
        assumed_align=4,
    )
    fake_receiver = make_fake_tensor(
        cutlass.Int32,
        (dynamic_edges,),
        key.layouts[5],
        assumed_align=4,
    )
    fake_directed_to_pair = make_fake_tensor(
        cutlass.Int32,
        (dynamic_edges,),
        key.layouts[6],
        assumed_align=4,
    )
    fake_grad_node = make_fake_tensor(
        cutlass.Float32,
        (dynamic_nodes, spec.node_width),
        key.layouts[7],
        assumed_align=_ALIGNMENT,
    )
    fake_grad_edge = make_fake_tensor(
        cutlass.Float32,
        (dynamic_edges, spec.edge_width),
        key.layouts[8],
        assumed_align=_ALIGNMENT,
    )
    operation = _EdgeOwnedNodeEdgeVJP(spec)
    compiled = compile_kernel(
        cute.compile,
        operation,
        fake_weight,
        fake_node,
        fake_edge,
        fake_grad_output,
        fake_sender,
        fake_receiver,
        fake_directed_to_pair,
        fake_grad_node,
        fake_grad_edge,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def _pair_compile_key(
    tensors: tuple[torch.Tensor, ...],
    spec: EdgeOwnedVJPSpec,
    compute_node_grad: bool,
) -> _CompileKey:
    device_index = tensors[0].device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _CompileKey(
        device_index=device_index,
        architecture=torch.cuda.get_device_capability(device_index),
        descriptor=(*_descriptor_signature(spec), "pair_features", compute_node_grad),
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_PAIR_CACHE, _LOCK)
def _get_pair_compiled(key: _CompileKey) -> Any:
    spec = vjp_spec_for_descriptor(key.descriptor[0], key.descriptor[2])
    dynamic_nodes = cute.sym_int32()
    dynamic_edges = cute.sym_int32()
    dynamic_pairs = cute.sym_int32()
    fake_weight = make_fake_tensor(
        cutlass.Float32,
        (dynamic_pairs, spec.weight_width),
        key.layouts[0],
        assumed_align=_ALIGNMENT,
    )
    fake_node = make_fake_tensor(
        cutlass.Float32,
        (dynamic_nodes, spec.node_width),
        key.layouts[1],
        assumed_align=_ALIGNMENT,
    )
    fake_pair_edge = make_fake_tensor(
        cutlass.Float32,
        (dynamic_pairs, spec.edge_width),
        key.layouts[2],
        assumed_align=_ALIGNMENT,
    )
    fake_grad_output = make_fake_tensor(
        cutlass.Float32,
        (dynamic_nodes, spec.output_width),
        key.layouts[3],
        assumed_align=_ALIGNMENT,
    )
    fake_sender = make_fake_tensor(
        cutlass.Int32,
        (dynamic_edges,),
        key.layouts[4],
        assumed_align=4,
    )
    fake_receiver = make_fake_tensor(
        cutlass.Int32,
        (dynamic_edges,),
        key.layouts[5],
        assumed_align=4,
    )
    operation = _PairOwnedNodeEdgeVJP(spec)
    compute_node_grad = key.descriptor[-1]
    outputs = []
    if compute_node_grad:
        outputs.append(
            make_fake_tensor(
                cutlass.Float32,
                (dynamic_nodes, spec.node_width),
                key.layouts[6],
                assumed_align=_ALIGNMENT,
            )
        )
    fake_grad_pair_edge = make_fake_tensor(
        cutlass.Float32,
        (dynamic_pairs, spec.edge_width),
        key.layouts[-1],
        assumed_align=_ALIGNMENT,
    )
    compiled = compile_kernel(
        cute.compile,
        operation if compute_node_grad else operation.edge_only,
        fake_weight,
        fake_node,
        fake_pair_edge,
        fake_grad_output,
        fake_sender,
        fake_receiver,
        *outputs,
        fake_grad_pair_edge,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def _validate_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device != device or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor on {device}")
    if tuple(tensor.shape) != shape or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {shape}")
    if tensor.data_ptr() % (4 if dtype == torch.int32 else _ALIGNMENT):
        raise ValueError(f"{name} does not satisfy the required alignment")


def _validate_launch(
    weight: torch.Tensor,
    node: torch.Tensor,
    edge: torch.Tensor,
    grad_output: torch.Tensor,
    sender: torch.Tensor,
    receiver: torch.Tensor,
    directed_to_pair: torch.Tensor,
    grad_node: torch.Tensor,
    grad_edge: torch.Tensor,
    spec: EdgeOwnedVJPSpec,
) -> tuple[torch.Tensor, ...]:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - import-failure invariant
        raise RuntimeError(
            f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
        )
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda:
        raise ValueError("weight must be a CUDA tensor")
    device = weight.device
    node_count = int(node.shape[0])
    edge_count = int(edge.shape[0])
    pair_count = int(weight.shape[0])
    try:
        expected = vjp_spec_for_descriptor(spec.descriptor, spec.channels)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("spec must select a canonical descriptor") from error
    # Canonical specs take this identity fast path. Dataclass equality also
    # accepts an exact immutable copy without rebuilding descriptor tuples.
    if spec is not expected and spec != expected:
        raise ValueError(f"spec must be canonical descriptor {spec.descriptor}")

    float_tensors = (
        ("weight", weight, (pair_count, spec.weight_width)),
        ("node", node, (node_count, spec.node_width)),
        ("edge", edge, (edge_count, spec.edge_width)),
        ("grad_output", grad_output, (node_count, spec.output_width)),
        ("grad_node", grad_node, (node_count, spec.node_width)),
        ("grad_edge", grad_edge, (edge_count, spec.edge_width)),
    )
    for name, tensor, shape in float_tensors:
        _validate_tensor(name, tensor, dtype=torch.float32, shape=shape, device=device)
    for name, tensor in (
        ("sender", sender),
        ("receiver", receiver),
        ("directed_to_pair", directed_to_pair),
    ):
        _validate_tensor(
            name,
            tensor,
            dtype=torch.int32,
            shape=(edge_count,),
            device=device,
        )
    if node_count == 0:
        raise ValueError("node must contain at least one row")
    if edge_count and pair_count == 0:
        raise ValueError("weight must cover at least one pair when edges are present")
    _validate_mace_address_ranges(
        spec=spec,
        node_count=node_count,
        pair_count=pair_count,
        edge_count=edge_count,
        pair_features=False,
    )
    return (
        weight,
        node,
        edge,
        grad_output,
        sender,
        receiver,
        directed_to_pair,
        grad_node,
        grad_edge,
    )


def launch_edge_owned_vjp(
    weight: torch.Tensor,
    node: torch.Tensor,
    edge: torch.Tensor,
    grad_output: torch.Tensor,
    sender: torch.Tensor,
    receiver: torch.Tensor,
    directed_to_pair: torch.Tensor,
    grad_node: torch.Tensor,
    grad_edge: torch.Tensor,
    *,
    spec: EdgeOwnedVJPSpec,
) -> None:
    """Launch either interaction into outputs; ``grad_node`` must be zero.

    The kernel atomically accumulates dNode and overwrites every dSH row.  The
    explicit output API lets a benchmark time the required dNode zero-fill
    separately, exactly as it does for cuEq.
    """
    tensors = _validate_launch(
        weight,
        node,
        edge,
        grad_output,
        sender,
        receiver,
        directed_to_pair,
        grad_node,
        grad_edge,
        spec,
    )
    if torch.cuda.get_device_capability(weight.device) not in ((8, 0), (9, 0)):
        raise RuntimeError("the edge-owned MACE VJP requires exact SM80 or SM90")
    if edge.shape[0] == 0:
        return
    key = _compile_key(tensors, spec)
    with torch.cuda.device(weight.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(weight.device)
        compiled(*tensors, CUstream(stream))


def run_edge_owned_vjp(
    weight: torch.Tensor,
    node: torch.Tensor,
    edge: torch.Tensor,
    grad_output: torch.Tensor,
    sender: torch.Tensor,
    receiver: torch.Tensor,
    directed_to_pair: torch.Tensor,
    *,
    spec: EdgeOwnedVJPSpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate outputs, zero dNode, and launch either interaction VJP."""
    _validate_mace_address_ranges(
        spec=spec,
        node_count=int(node.shape[0]),
        pair_count=int(weight.shape[0]),
        edge_count=int(edge.shape[0]),
        pair_features=False,
    )
    grad_node = torch.zeros_like(node)
    grad_edge = torch.empty_like(edge)
    launch_edge_owned_vjp(
        weight,
        node,
        edge,
        grad_output,
        sender,
        receiver,
        directed_to_pair,
        grad_node,
        grad_edge,
        spec=spec,
    )
    return grad_node, grad_edge


def run_pair_owned_vjp(
    weight: torch.Tensor,
    node: torch.Tensor,
    pair_edge: torch.Tensor,
    grad_output: torch.Tensor,
    sender: torch.Tensor,
    receiver: torch.Tensor,
    *,
    spec: EdgeOwnedVJPSpec,
    compute_node_grad: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Return (optional dNode, dPairSH) from exact dynamic reciprocal pairs."""
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - import-failure invariant
        raise RuntimeError(
            f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
        )
    if not isinstance(weight, torch.Tensor) or not weight.is_cuda:
        raise ValueError("weight must be a CUDA tensor")
    device = weight.device
    if torch.cuda.get_device_capability(device) not in ((8, 0), (9, 0)):
        raise RuntimeError("the pair-feature MACE VJP requires exact SM80 or SM90")
    node_count = int(node.shape[0])
    pair_count = int(pair_edge.shape[0])
    edge_count = int(sender.shape[0])
    expected = vjp_spec_for_descriptor(spec.descriptor, spec.channels)
    if spec is not expected and spec != expected:
        raise ValueError("spec must be one production-derived interaction contract")
    _validate_mace_address_ranges(
        spec=spec,
        node_count=node_count,
        pair_count=pair_count,
        edge_count=edge_count,
        pair_features=True,
    )
    grad_node = torch.zeros_like(node) if compute_node_grad else None
    grad_pair_edge = torch.empty_like(pair_edge)
    values = (
        ("weight", weight, torch.float32, (pair_count, spec.weight_width)),
        ("node", node, torch.float32, (node_count, spec.node_width)),
        ("pair_edge", pair_edge, torch.float32, (pair_count, spec.edge_width)),
        ("grad_output", grad_output, torch.float32, (node_count, spec.output_width)),
        ("sender", sender, torch.int32, (edge_count,)),
        ("receiver", receiver, torch.int32, (edge_count,)),
        (
            "grad_pair_edge",
            grad_pair_edge,
            torch.float32,
            (pair_count, spec.edge_width),
        ),
    )
    for name, tensor, dtype, shape in values:
        _validate_tensor(name, tensor, dtype=dtype, shape=shape, device=device)
    if grad_node is not None:
        _validate_tensor(
            "grad_node", grad_node, dtype=torch.float32, shape=node.shape, device=device
        )
    if node_count == 0 or pair_count == 0 or edge_count != 2 * pair_count:
        raise ValueError("pair-owned VJP requires N > 0 and E = 2P > 0")
    tensors = (
        weight,
        node,
        pair_edge,
        grad_output,
        sender,
        receiver,
        *((grad_node,) if grad_node is not None else ()),
        grad_pair_edge,
    )
    key = _pair_compile_key(tensors, spec, compute_node_grad)
    with torch.cuda.device(device):
        compiled = _get_pair_compiled(key)
        stream = current_cuda_stream_handle(device)
        compiled(*tensors, CUstream(stream))
    return grad_node, grad_pair_edge


__all__ = (
    "CUTE_AVAILABLE",
    "launch_edge_owned_vjp",
    "run_edge_owned_vjp",
    "run_pair_owned_vjp",
)
