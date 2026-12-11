# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared host boundary for native inverse-Wigner and Conv1 gate adjoints.

SM80 and SM90 own their UMA-S schedules. UMA-M retains its descriptor-tiled
implementation. Validation, outputs, symbolic compilation and caches stay here;
the vector-row helpers are shared by SM80 and the UMA-M device body.
"""

from __future__ import annotations

import importlib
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
from nvalchemi_models.models.uma._kernels._registry import (
    get_backend_for_capability,
    import_backend_component,
    supports_capability,
)
from nvalchemi_models.models.uma._kernels.common.post_reduce_forward import (
    CHANNELS,
)
from nvalchemi_models.models.uma._kernels.post_reduce_layout import (
    PostReduceLayout,
    make_post_reduce_layout,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_S, UMASpec, get_uma_spec

_VECTOR_CHANNELS = 4
_WARP_THREADS = 32
_WARPS = 4
_CTA_THREADS = _WARPS * _WARP_THREADS
_AUXILIARY_ROWS = 3
_RAW_ROWS = (5, 4, 2)
_SM80_PRIVATE_AGGREGATE_BLOCKS = 4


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


@dataclass(frozen=True, slots=True)
class _CompileKey:
    device_index: int
    architecture: tuple[int, int]
    private_aggregate_blocks: int
    spec_cache_key: tuple[int | float, ...]
    layouts: tuple[tuple[int, ...], ...]


_LOCK = threading.RLock()
_CACHE: dict[tuple[_CompileKey, bool | None], Any] = {}
_TABLES: dict[tuple[int, bool], torch.Tensor] = {}
_DEVICE_SMS: dict[int, int] = {}


if CUTE_AVAILABLE:

    @cutlass.dsl_user_op
    def _copy_async(dst, src, size, modifier, *, loc=None, ip=None):
        """Issue an asynchronous shared copy through the public CuTe primitive."""
        from cutlass.experimental import primitives as prims

        prims.cp_async_shared_global(dst.llvm_ptr, src.llvm_ptr, size, modifier, loc=loc, ip=ip)

    # Keep the float4 lane primitives beside the retained UMA-S kernel. The
    # descriptor-tiled UMA-M module imports them after this module initializes.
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
            (1, CHANNELS),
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
            (1, CHANNELS),
            (row, 0),
            loc=loc,
            ip=ip,
        )
        partition = thr_copy.partition_D(tile, loc=loc, ip=ip)
        cute.copy(tiled_copy, fragment, partition, loc=loc, ip=ip)

    def _make_vector_copy() -> cute.TiledCopy:
        vector_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float32,
            num_bits_per_copy=128,
        )
        # T(lane, value) -> channel = 4 * lane + value.
        return cute.make_tiled_copy_tv(
            vector_atom,
            cute.make_layout(
                (1, _WARP_THREADS),
                stride=(_WARP_THREADS, 1),
            ),
            cute.make_layout(
                (1, _VECTOR_CHANNELS),
                stride=(_VECTOR_CHANNELS, 1),
            ),
        )


def _availability_reason(device: torch.device) -> str | None:
    if not CUTE_AVAILABLE:
        assert _IMPORT_ERROR is not None  # noqa: S101 - Failed optional import records its original exception.
        return f"CuTe DSL import failed: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}"
    return _unavailable_reason(device)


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
    architecture = torch.cuda.get_device_capability(index)
    private_aggregate_blocks = 0
    if supports_capability(architecture):
        backend = get_backend_for_capability(architecture)
        policy = import_backend_component(backend, "policy_module")
        private_aggregate_blocks = policy.post_reduce_private_aggregate_blocks(spec)
    return _CompileKey(
        device_index=index,
        architecture=architecture,
        private_aggregate_blocks=private_aggregate_blocks,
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


def _make_operation(key: _CompileKey, *, spec: UMASpec, layout: PostReduceLayout) -> Any:
    """Select one maintained device schedule without changing the host ABI."""
    if spec.cache_key != UMA_S.cache_key:
        module = importlib.import_module(
            "nvalchemi_models.models.uma._kernels.common.post_reduce_backward_tiled"
        )
        return module._TiledPostReduceTargetGateBackward(layout)
    module = importlib.import_module(
        "nvalchemi_models.models.uma._kernels.sm80.post_reduce_backward"
    )
    return module._PostReduceTargetGateBackward(
        private_aggregate_blocks=key.private_aggregate_blocks
    )


def _get_compiled(
    key: _CompileKey,
    *,
    spec: UMASpec,
    layout: PostReduceLayout,
    nodes_count: int,
    edges_count: int,
) -> Any:
    with _LOCK:
        sm90_module = None
        node_owned = None
        if key.architecture == (9, 0) and spec.cache_key == UMA_S.cache_key:
            sm90_module = importlib.import_module(
                "nvalchemi_models.models.uma._kernels.sm90.post_reduce_backward"
            )
            node_owned = sm90_module.uses_node_schedule(nodes_count, edges_count)
        cache_key = (key, node_owned)
        cached = _CACHE.get(cache_key)
        if cached is not None:
            return cached
        if key.spec_cache_key != spec.cache_key:
            raise RuntimeError("backward compile key and UMA spec disagree")

        edges = cute.sym_int32()
        nodes = cute.sym_int32()
        row_boundaries = cute.sym_int32()
        aggregate_width = layout.logical_path_count * spec.hidden_channels
        fake_tensors = (
            _fake_tensor(
                cutlass.Float32,
                (nodes, aggregate_width),
                key.layouts[0],
            ),
            _fake_tensor(
                cutlass.Float32,
                (nodes, spec.full_rows, spec.sphere_channels),
                key.layouts[1],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_activated_width),
                key.layouts[2],
            ),
            _fake_tensor(
                cutlass.Float32,
                (spec.conv2_output_widths[0],),
                key.layouts[3],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.compact_wigner_width),
                key.layouts[4],
            ),
            _fake_tensor(
                cutlass.Int32,
                (row_boundaries,),
                key.layouts[5],
                alignment=4,
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_auxiliary_width),
                key.layouts[6],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_raw_output_widths[0]),
                key.layouts[7],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_raw_output_widths[1]),
                key.layouts[8],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.conv1_raw_output_widths[2]),
                key.layouts[9],
            ),
            _fake_tensor(
                cutlass.Float32,
                (edges, spec.compact_wigner_width),
                key.layouts[10],
            ),
        )
        emit_row_scale = len(key.layouts) == 12
        if emit_row_scale and sm90_module is None:
            raise ValueError("producer row scales currently require SM90 UMA-S")
        metadata = ()
        if sm90_module is not None:
            sms = _DEVICE_SMS.get(key.device_index)
            if sms is None:
                sms = torch.cuda.get_device_properties(key.device_index).multi_processor_count
                _DEVICE_SMS[key.device_index] = sms
            operation, values = sm90_module.prepare_operation(
                node_owned=node_owned, sms=sms, emit_row_scale=emit_row_scale
            )
            table_key = (key.device_index, node_owned)
            table = _TABLES.get(table_key)
            if table is None:
                # The host-sequence upload completes before publishing the table
                # for use from any CUDA stream on this device.
                table = torch.tensor(
                    values, dtype=torch.int32, device=torch.device("cuda", key.device_index)
                )
                _TABLES[table_key] = table
            metadata = (table,)
            fake_tensors = (*fake_tensors, _fake_tensor(cutlass.Int32, (len(values),), (1,)))
        else:
            operation = _make_operation(key, spec=spec, layout=layout)
        compiled = compile_kernel(
            cute.compile,
            operation,
            *fake_tensors,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
            **(
                {
                    "mRowScale": _fake_tensor(cutlass.Float32, (edges,), (1,))
                    if emit_row_scale
                    else None
                }
                if sm90_module is not None
                else {}
            ),
        )
        _CACHE[cache_key] = (compiled, metadata)
        return compiled, metadata


def _validate_inputs(
    grad_aggregates: torch.Tensor,
    grad_node: torch.Tensor,
    source: torch.Tensor,
    bias: torch.Tensor,
    wigner: torch.Tensor,
    target_row_ptr: torch.Tensor,
    auxiliary: torch.Tensor,
    *,
    spec: UMASpec,
    layout: PostReduceLayout,
) -> tuple[int, int, torch.device]:
    specifications = (
        ("grad_aggregates", grad_aggregates, torch.float32, 2),
        ("grad_node", grad_node, torch.float32, 3),
        ("source", source, torch.float32, 2),
        ("bias", bias, torch.float32, 1),
        ("wigner", wigner, torch.float32, 2),
        ("target_row_ptr", target_row_ptr, torch.int32, 1),
        ("auxiliary", auxiliary, torch.float32, 2),
    )
    for name, tensor, dtype, ndim in specifications:
        _validate_tensor(tensor, name=name, dtype=dtype, ndim=ndim)
    if target_row_ptr.numel() == 0:
        raise ValueError("target_row_ptr must contain at least one boundary")

    nodes = int(target_row_ptr.shape[0]) - 1
    edges = int(source.shape[0])
    aggregate_width = layout.logical_path_count * spec.hidden_channels
    expected_shapes = (
        ("grad_aggregates", grad_aggregates, (nodes, aggregate_width)),
        (
            "grad_node",
            grad_node,
            (nodes, spec.full_rows, spec.sphere_channels),
        ),
        ("source", source, (edges, spec.conv1_activated_width)),
        ("bias", bias, (spec.conv2_output_widths[0],)),
        ("wigner", wigner, (edges, spec.compact_wigner_width)),
        ("target_row_ptr", target_row_ptr, (nodes + 1,)),
        ("auxiliary", auxiliary, (edges, spec.conv1_auxiliary_width)),
    )
    device = source.device
    for name, tensor, expected in expected_shapes:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {list(expected)}")
        if tensor.device != device:
            raise ValueError("all fused-backward tensors must share one CUDA device")
        alignment = 4 if tensor.dtype == torch.int32 else _ALIGNMENT
        if tensor.data_ptr() % alignment:
            raise ValueError(f"{name} storage must be {alignment}-byte aligned")
    return nodes, edges, device


def run_fused_target_gate_backward(
    grad_aggregates: torch.Tensor,
    grad_node: torch.Tensor,
    source: torch.Tensor,
    bias: torch.Tensor,
    wigner: torch.Tensor,
    target_row_ptr: torch.Tensor,
    auxiliary: torch.Tensor,
    *,
    spec: UMASpec = UMA_S,
    row_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return raw0/raw1/raw2 and dWigner without a grad-source arena."""
    target_row_ptr = compact_indices(target_row_ptr, name="target_row_ptr")
    spec = _canonical_spec(spec)
    layout = make_post_reduce_layout(spec)
    nodes, edges, device = _validate_inputs(
        grad_aggregates,
        grad_node,
        source,
        bias,
        wigner,
        target_row_ptr,
        auxiliary,
        spec=spec,
        layout=layout,
    )
    raw0 = torch.empty(
        (edges, spec.conv1_raw_output_widths[0]),
        dtype=torch.float32,
        device=device,
    )
    raw1 = torch.empty(
        (edges, spec.conv1_raw_output_widths[1]),
        dtype=torch.float32,
        device=device,
    )
    raw2 = torch.empty(
        (edges, spec.conv1_raw_output_widths[2]),
        dtype=torch.float32,
        device=device,
    )
    grad_wigner = torch.empty_like(wigner)
    if nodes == 0 and edges != 0:
        raise ValueError("a zero-node segment descriptor cannot contain edges")
    if edges == 0:
        return raw0, raw1, raw2, grad_wigner

    runtime_tensors = (
        grad_aggregates.detach(),
        grad_node.detach(),
        source.detach(),
        bias.detach(),
        wigner.detach(),
        target_row_ptr.detach(),
        auxiliary.detach(),
        raw0,
        raw1,
        raw2,
        grad_wigner,
    )
    reason = _availability_reason(device)
    if reason is not None:
        raise RuntimeError(reason)
    with torch.cuda.device(device):
        if row_scale is not None:
            _validate_tensor(row_scale, name="row_scale", dtype=torch.float32, ndim=1)
            if (
                row_scale.device != device
                or row_scale.shape != (edges,)
                or not row_scale.is_contiguous()
                or row_scale.data_ptr() % _ALIGNMENT
            ):
                raise ValueError(
                    "row_scale must be aligned contiguous FP32[edges] on the input device"
                )
        key = _compile_key(
            runtime_tensors + ((row_scale,) if row_scale is not None else ()), spec=spec
        )
        compiled, metadata = _get_compiled(
            key, spec=spec, layout=layout, nodes_count=nodes, edges_count=edges
        )
        stream = torch.cuda.current_stream(device)
        if row_scale is None:
            compiled(*runtime_tensors, *metadata, CUstream(stream.cuda_stream))
        else:
            compiled(*runtime_tensors, *metadata, CUstream(stream.cuda_stream), row_scale)
    return raw0, raw1, raw2, grad_wigner


__all__ = ["run_fused_target_gate_backward"]
