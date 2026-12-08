# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MACE pair-major CuTe VJP without an explicit reciprocal-row table.

For ``P`` reciprocal pairs, this kernel requires directed rows laid out as
``[forward P][reverse P]``.  One CTA owns a short run of pairs and computes the
two edge rows as ``p`` and ``P + p`` inside the kernel.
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

from .specs import (
    UniformPathSpec,
    descriptor_spec,
    layer_spec,
)

_DEFAULT_PAIRS_PER_CTA = 8
_SUPPORTED_PAIRS_PER_CTA = frozenset({1, 2, 4, 8, 16})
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
    """Shape-dynamic key for one algebra/channel descriptor and schedule."""

    device_index: int
    architecture: tuple[int, int]
    descriptor: str
    channels: int
    pairs_per_cta: int
    pair_features: bool
    layouts: tuple[tuple[int, ...], ...]

    @property
    def layer(self) -> int:
        """Expose the historical MPA algebra index to audit tools only."""
        return descriptor_spec(self.descriptor, self.channels).legacy_layer


_LOCK = threading.RLock()
_CACHE: dict[_CompileKey, Any] = {}


if CUTE_AVAILABLE:

    class _PairWeightVJP:
        """Specialized scalar-path contraction for pair-major MACE edges."""

        def __init__(
            self,
            spec: UniformPathSpec,
            pairs_per_cta: int,
            pair_features: bool = False,
        ) -> None:
            self.spec = spec
            self.pairs_per_cta = pairs_per_cta
            self.pair_features = pair_features
            self.path_weights = tuple(path.weight for path in spec.paths)
            self.path_nodes = tuple(path.node for path in spec.paths)
            self.path_edges = tuple(path.edge for path in spec.paths)
            self.path_outputs = tuple(path.output for path in spec.paths)
            self.path_coefficients = tuple(path.coefficient for path in spec.paths)

        @cute.jit
        def __call__(
            self,
            m_grad_output: cute.Tensor,
            m_node: cute.Tensor,
            m_edge: cute.Tensor,
            m_sender: cute.Tensor,
            m_receiver: cute.Tensor,
            m_grad_weight: cute.Tensor,
            stream: CUstream,
        ) -> None:
            self.kernel(
                m_grad_output,
                m_node,
                m_edge,
                m_sender,
                m_receiver,
                m_grad_weight,
            ).launch(
                grid=[cute.ceil_div(m_grad_weight.shape[0], self.pairs_per_cta), 1, 1],
                block=[self.spec.channels, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            m_grad_output: cute.Tensor,
            m_node: cute.Tensor,
            m_edge: cute.Tensor,
            m_sender: cute.Tensor,
            m_receiver: cute.Tensor,
            m_grad_weight: cute.Tensor,
        ) -> None:
            channel, _, _ = cute.arch.thread_idx()
            block, _, _ = cute.arch.block_idx()
            first_pair = block * self.pairs_per_cta
            accumulators = cute.make_rmem_tensor(
                cute.make_layout((self.spec.weight_segments,)),
                cutlass.Float32,
            )
            node_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.node_segments,)),
                cutlass.Float32,
            )
            edge_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.edge_segments,)),
                cutlass.Float32,
            )
            output_values = cute.make_rmem_tensor(
                cute.make_layout((self.spec.output_segments,)),
                cutlass.Float32,
            )
            real_pair_count = (
                m_edge.shape[0] if cutlass.const_expr(self.pair_features) else m_edge.shape[0] // 2
            )

            for local_pair in cutlass.range_constexpr(self.pairs_per_cta):
                pair = first_pair + local_pair
                if pair < m_grad_weight.shape[0]:
                    accumulators.fill(0.0)
                    if pair < real_pair_count:
                        for pair_side in cutlass.range_constexpr(2):
                            edge_row = pair + pair_side * real_pair_count
                            source = m_sender[edge_row]
                            destination = m_receiver[edge_row]
                            for node_segment in cutlass.range_constexpr(self.spec.node_segments):
                                node_values[node_segment] = m_node[
                                    (source, node_segment * self.spec.channels + channel)
                                ]
                            for edge_segment in cutlass.range_constexpr(self.spec.edge_segments):
                                feature_row = (
                                    pair if cutlass.const_expr(self.pair_features) else edge_row
                                )
                                edge_value = m_edge[(feature_row, edge_segment)]
                                if cutlass.const_expr(
                                    self.pair_features and _SH_PARITY[edge_segment] < 0
                                ):
                                    if pair_side == 1:
                                        edge_value = -edge_value
                                edge_values[edge_segment] = edge_value
                            for output_segment in cutlass.range_constexpr(
                                self.spec.output_segments
                            ):
                                output_values[output_segment] = m_grad_output[
                                    (destination, output_segment * self.spec.channels + channel)
                                ]
                            for path_index in cutlass.range_constexpr(len(self.path_weights)):
                                weight_segment = self.path_weights[path_index]
                                value = (
                                    cutlass.Float32(self.path_coefficients[path_index])
                                    * node_values[self.path_nodes[path_index]]
                                    * edge_values[self.path_edges[path_index]]
                                    * output_values[self.path_outputs[path_index]]
                                )
                                accumulators[weight_segment] += value
                    for weight_segment in cutlass.range_constexpr(self.spec.weight_segments):
                        m_grad_weight[(pair, weight_segment * self.spec.channels + channel)] = (
                            accumulators[weight_segment]
                        )


def _compile_key(
    tensors: tuple[torch.Tensor, ...],
    descriptor: str,
    channels: int,
    pairs_per_cta: int,
    pair_features: bool,
) -> _CompileKey:
    device_index = tensors[0].device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _CompileKey(
        device_index=device_index,
        architecture=torch.cuda.get_device_capability(device_index),
        descriptor=descriptor,
        channels=channels,
        pairs_per_cta=pairs_per_cta,
        pair_features=pair_features,
        layouts=tuple(tuple(int(stride) for stride in tensor.stride()) for tensor in tensors),
    )


@cached_kernel(_CACHE, _LOCK)
def _get_compiled(key: _CompileKey) -> Any:
    spec = descriptor_spec(key.descriptor, key.channels)
    dynamic_nodes = cute.sym_int32()
    dynamic_edges = cute.sym_int32()
    dynamic_pairs = cute.sym_int32()
    fake_grad_output = make_fake_tensor(
        cutlass.Float32,
        (dynamic_nodes, spec.output_width),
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
        (
            dynamic_pairs if key.pair_features else dynamic_edges,
            spec.edge_width,
        ),
        key.layouts[2],
        assumed_align=_ALIGNMENT,
    )
    fake_sender = make_fake_tensor(
        cutlass.Int32,
        (dynamic_edges,),
        key.layouts[3],
        assumed_align=4,
    )
    fake_receiver = make_fake_tensor(
        cutlass.Int32,
        (dynamic_edges,),
        key.layouts[4],
        assumed_align=4,
    )
    fake_grad_weight = make_fake_tensor(
        cutlass.Float32,
        (dynamic_pairs, spec.weight_width),
        key.layouts[5],
        assumed_align=_ALIGNMENT,
    )
    operation = _PairWeightVJP(spec, key.pairs_per_cta, key.pair_features)
    compiled = compile_kernel(
        cute.compile,
        operation,
        fake_grad_output,
        fake_node,
        fake_edge,
        fake_sender,
        fake_receiver,
        fake_grad_weight,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    return compiled


def run_pair_weight_vjp(
    grad_output: torch.Tensor,
    node_features: torch.Tensor,
    edge_features: torch.Tensor,
    sender: torch.Tensor,
    receiver: torch.Tensor,
    *,
    descriptor: str | None = None,
    channels: int | None = None,
    layer: int | None = None,
    pairs_per_cta: int = _DEFAULT_PAIRS_PER_CTA,
    output_pair_count: int | None = None,
    pair_features: bool = False,
) -> torch.Tensor:
    """Launch one pair-major derivative kernel with an optional zero tail."""
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - import-failure invariant
        raise RuntimeError(
            f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
        )
    tensors = (grad_output, node_features, edge_features, sender, receiver)
    if not all(tensor.is_cuda for tensor in tensors):
        raise ValueError("pair-weight VJP tensors must be CUDA tensors")
    capability = torch.cuda.get_device_capability(grad_output.device)
    if capability not in ((8, 0), (9, 0)):
        raise RuntimeError("the MACE pair-weight VJP requires exact SM80 or SM90")
    if isinstance(pairs_per_cta, bool) or not isinstance(pairs_per_cta, int):
        raise TypeError("pairs_per_cta must be an integer")
    if pairs_per_cta not in _SUPPORTED_PAIRS_PER_CTA:
        choices = ", ".join(str(value) for value in sorted(_SUPPORTED_PAIRS_PER_CTA))
        raise ValueError(f"pairs_per_cta must be one of: {choices}")
    if not isinstance(pair_features, bool):
        raise TypeError("pair_features must be a bool")
    if edge_features.shape[0] == 0 or (not pair_features and edge_features.shape[0] % 2):
        raise ValueError("pair-major edge features must contain valid positive rows")
    if layer is not None:
        if descriptor is not None or channels is not None:
            raise ValueError("layer cannot be combined with descriptor or channels")
        spec = layer_spec(layer)
    else:
        if descriptor is None or channels is None:
            raise ValueError("descriptor and channels are required")
        spec = descriptor_spec(descriptor, channels)
    pair_count = edge_features.shape[0] if pair_features else edge_features.shape[0] // 2
    if sender.shape != (2 * pair_count,) or receiver.shape != (2 * pair_count,):
        raise ValueError("pair-major endpoints must have shape [2P]")
    if output_pair_count is None:
        output_pair_count = pair_count
    if isinstance(output_pair_count, bool) or not isinstance(output_pair_count, int):
        raise TypeError("output_pair_count must be an integer")
    if output_pair_count < pair_count:
        raise ValueError("output_pair_count must cover every real physical pair")
    _validate_mace_address_ranges(
        spec=spec,
        node_count=int(node_features.shape[0]),
        pair_count=int(pair_count),
        edge_count=int(sender.shape[0]),
        pair_features=pair_features,
        output_pair_count=output_pair_count,
    )
    grad_weight = torch.empty(
        (output_pair_count, spec.weight_width),
        dtype=torch.float32,
        device=grad_output.device,
    )
    launch_tensors = (*tensors, grad_weight)
    key = _compile_key(
        launch_tensors,
        spec.descriptor,
        spec.channels,
        pairs_per_cta,
        pair_features,
    )
    with torch.cuda.device(grad_output.device):
        compiled = _get_compiled(key)
        stream = current_cuda_stream_handle(grad_output.device)
        compiled(*launch_tensors, CUstream(stream))
    return grad_weight


__all__ = ("CUTE_AVAILABLE", "run_pair_weight_vjp")
