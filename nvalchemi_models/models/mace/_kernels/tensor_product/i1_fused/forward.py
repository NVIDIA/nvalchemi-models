# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict-FP32 merged interaction-1 forward for reciprocal pair features."""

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
from nvalchemi_models.models.mace._kernels.tensor_product.specs import (
    InteractionForwardSpec,
    forward_spec_for_layer,
)

_LAYER = 1
_CHANNELS = 128
_THREADS = 128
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
    """Shape-dynamic key: runtime N/E/P and topology values are absent."""

    device_index: int
    architecture: tuple[int, int]
    descriptor: tuple[Any, ...]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


def _descriptor_signature(spec: InteractionForwardSpec) -> tuple[Any, ...]:
    return (
        "mace_i1_fused_pair_feature_forward_v1",
        spec.layer,
        spec.channels,
        spec.weight_segments,
        spec.node_segments,
        spec.edge_segments,
        spec.output_segments,
        tuple(
            (
                band.index,
                band.output_start,
                band.output_stop,
                band.weight_start,
                band.weight_stop,
                tuple(
                    (
                        group.weight,
                        group.node,
                        tuple(
                            (
                                path.weight,
                                path.node,
                                path.edge,
                                path.output,
                                path.coefficient,
                            )
                            for path in group.paths
                        ),
                    )
                    for group in band.product_groups
                ),
            )
            for band in spec.bands
        ),
    )


if CUTE_AVAILABLE:

    class _I1FusedPairFeatureForward:
        """One receiver CTA evaluates both interaction-1 output bands."""

        def __init__(self, spec: InteractionForwardSpec) -> None:
            if spec.layer != _LAYER or len(spec.bands) != 2:
                raise ValueError("the fused pair-feature forward accepts only interaction 1")
            self.spec = spec
            self.band0 = spec.bands[0]
            self.band1 = spec.bands[1]

        @cute.jit
        def __call__(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mPairSH: cute.Tensor,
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
                mPairSH,
                mSender,
                mDirectedToPair,
                mRowPtr,
                mEdgeIds,
                mOutput,
            ).launch(
                grid=[mRowPtr.shape[0] - 1, 1, 1],
                block=[_THREADS, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mWeight: cute.Tensor,
            mNode: cute.Tensor,
            mPairSH: cute.Tensor,
            mSender: cute.Tensor,
            mDirectedToPair: cute.Tensor,
            mRowPtr: cute.Tensor,
            mEdgeIds: cute.Tensor,
            mOutput: cute.Tensor,
        ) -> None:
            node, _, _ = cute.arch.block_idx()
            channel, _, _ = cute.arch.thread_idx()
            band0 = self.band0
            band1 = self.band1

            accumulators = cute.make_rmem_tensor(
                cute.make_layout((self.spec.output_segments,)),
                cutlass.Float32,
            )
            # Seven is the larger band's radial extent.  The same scratch is
            # overwritten by band 1 after band 0's paths are complete.
            radial_values = cute.make_rmem_tensor(
                cute.make_layout((band0.weight_stop - band0.weight_start,)),
                cutlass.Float32,
            )
            node_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.node_segments,)),
                cutlass.Float32,
            )
            pair_sh_values = cute.make_rmem_tensor(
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
                for node_index in cutlass.range_constexpr(self.spec.node_segments):
                    node_values[node_index] = mNode[(source, node_index * _CHANNELS + channel)]
                for sh_index in cutlass.range_constexpr(self.spec.edge_segments):
                    sh_value = mPairSH[(pair, sh_index)]
                    if cutlass.const_expr(_SH_PARITY[sh_index] < 0):
                        # Exact reciprocal ordering is [forward P][reverse P].
                        if edge >= mPairSH.shape[0]:
                            sh_value = -sh_value
                    pair_sh_values[sh_index] = sh_value

                for weight_index in cutlass.range_constexpr(band0.weight_stop - band0.weight_start):
                    radial_values[weight_index] = mWeight[
                        (
                            pair,
                            (band0.weight_start + weight_index) * _CHANNELS + channel,
                        )
                    ]
                for group_index in cutlass.range_constexpr(len(band0.product_groups)):
                    group = band0.product_groups[group_index]
                    product = (
                        radial_values[group.weight - band0.weight_start] * node_values[group.node]
                    )
                    for path_index in cutlass.range_constexpr(len(group.paths)):
                        path = group.paths[path_index]
                        accumulators[path.output] += (
                            product * pair_sh_values[path.edge] * cutlass.Float32(path.coefficient)
                        )

                for weight_index in cutlass.range_constexpr(band1.weight_stop - band1.weight_start):
                    radial_values[weight_index] = mWeight[
                        (
                            pair,
                            (band1.weight_start + weight_index) * _CHANNELS + channel,
                        )
                    ]
                for group_index in cutlass.range_constexpr(len(band1.product_groups)):
                    group = band1.product_groups[group_index]
                    product = (
                        radial_values[group.weight - band1.weight_start] * node_values[group.node]
                    )
                    for path_index in cutlass.range_constexpr(len(group.paths)):
                        path = group.paths[path_index]
                        accumulators[path.output] += (
                            product * pair_sh_values[path.edge] * cutlass.Float32(path.coefficient)
                        )

            for output_index in cutlass.range_constexpr(self.spec.output_segments):
                mOutput[(node, output_index * _CHANNELS + channel)] = accumulators[output_index]


def _compile_key(tensors: tuple[torch.Tensor, ...], spec: InteractionForwardSpec) -> _CompileKey:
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
    spec = forward_spec_for_layer(_LAYER)
    nodes = cute.sym_int32()
    edges = cute.sym_int32()
    pairs = cute.sym_int32()
    row_boundaries = cute.sym_int32()
    fake_tensors = (
        make_fake_tensor(
            cutlass.Float32,
            (pairs, spec.weight_width),
            key.layouts[0],
            assumed_align=_ALIGNMENT,
        ),
        make_fake_tensor(
            cutlass.Float32,
            (nodes, spec.node_width),
            key.layouts[1],
            assumed_align=_ALIGNMENT,
        ),
        make_fake_tensor(
            cutlass.Float32,
            (pairs, spec.edge_width),
            key.layouts[2],
            assumed_align=_ALIGNMENT,
        ),
        make_fake_tensor(cutlass.Int32, (edges,), key.layouts[3], assumed_align=4),
        make_fake_tensor(cutlass.Int32, (edges,), key.layouts[4], assumed_align=4),
        make_fake_tensor(
            cutlass.Int32,
            (row_boundaries,),
            key.layouts[5],
            assumed_align=4,
        ),
        make_fake_tensor(cutlass.Int32, (edges,), key.layouts[6], assumed_align=4),
        make_fake_tensor(
            cutlass.Float32,
            (nodes, spec.output_width),
            key.layouts[7],
            assumed_align=_ALIGNMENT,
        ),
    )
    compiled = compile_kernel(
        cute.compile,
        _I1FusedPairFeatureForward(spec),
        *fake_tensors,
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
    alignment = 4 if dtype == torch.int32 else _ALIGNMENT
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} does not satisfy {alignment}-byte alignment")
    if tensor.requires_grad:
        raise ValueError(f"{name} must be detached")


def run_i1_fused_pair_feature_forward(
    pair_weights: torch.Tensor,
    node_features: torch.Tensor,
    pair_sh: torch.Tensor,
    sender: torch.Tensor,
    directed_to_pair: torch.Tensor,
    row_ptr: torch.Tensor,
    edge_ids: torch.Tensor,
) -> torch.Tensor:
    """Return exact-node interaction-1 output from dynamic pair features."""
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - import-failure invariant
        raise RuntimeError(
            f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
        )
    if not isinstance(pair_weights, torch.Tensor) or not pair_weights.is_cuda:
        raise ValueError("pair_weights must be a CUDA tensor")
    device = pair_weights.device
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("the fused pair-feature forward requires an SM90 GPU")
    spec = forward_spec_for_layer(_LAYER)
    node_count = int(node_features.shape[0])
    pair_count = int(pair_weights.shape[0])
    edge_count = int(sender.shape[0])
    if node_count <= 0 or pair_count <= 0 or edge_count != 2 * pair_count:
        raise ValueError("fused pair-feature forward requires N>0, P>0, and E=2P")
    _validate_mace_address_ranges(
        spec=spec,
        node_count=node_count,
        pair_count=pair_count,
        edge_count=edge_count,
        pair_features=True,
        row_pointer_count=int(row_ptr.shape[0]),
    )
    output = torch.empty(
        (node_count, spec.output_width),
        dtype=torch.float32,
        device=device,
    )
    for name, tensor, dtype, shape in (
        ("pair_weights", pair_weights, torch.float32, (pair_count, spec.weight_width)),
        ("node_features", node_features, torch.float32, (node_count, spec.node_width)),
        ("pair_sh", pair_sh, torch.float32, (pair_count, spec.edge_width)),
        ("sender", sender, torch.int32, (edge_count,)),
        ("directed_to_pair", directed_to_pair, torch.int32, (edge_count,)),
        ("row_ptr", row_ptr, torch.int32, (node_count + 1,)),
        ("edge_ids", edge_ids, torch.int32, (edge_count,)),
        ("output", output, torch.float32, (node_count, spec.output_width)),
    ):
        _validate_tensor(name, tensor, dtype=dtype, shape=shape, device=device)
    tensors = (
        pair_weights,
        node_features,
        pair_sh,
        sender,
        directed_to_pair,
        row_ptr,
        edge_ids,
        output,
    )
    key = _compile_key(tensors, spec)
    with torch.cuda.device(device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(device)
        compiled(*tensors, CUstream(stream))
    return output


def clear_compiled_cache() -> None:
    """Drop all process-local fused-forward artifacts."""
    with _LOCK:
        _CACHE.clear()


def compiled_artifact_count() -> int:
    """Return the number of process-local fused-forward artifacts."""
    with _LOCK:
        return len(_CACHE)


__all__ = (
    "CUTE_AVAILABLE",
    "clear_compiled_cache",
    "compiled_artifact_count",
    "run_i1_fused_pair_feature_forward",
)
