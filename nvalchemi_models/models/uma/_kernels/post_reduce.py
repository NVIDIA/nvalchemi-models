# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched post-reduction UMA Conv2 boundary.

Conv1 still runs edgewise. Its activated rows are first rotated and reduced
into node-owned 128-channel inputs, so each physical Conv2 weight block executes
at node scale. The registered backward performs the node GEMM adjoint, a target-
resident inverse-Wigner plus gate adjoint, and Conv1 dX without applying the
gate adjoint twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.linear.plan import (
    CTACapPerSM,
    GroupedLinearPath,
    PreparedGroupedLinear,
)
from nvalchemi_models._kernels.fastf32.linear.route_schedule import (
    PreparedRouteSchedule,
    build_route_row_schedule_device,
)
from nvalchemi_models._kernels.fastf32.runtime import (
    decode_scheduler_policy,
)
from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    is_compiler_visible_tracing,
    validate_flattened_address_range,
)
from nvalchemi_models.models.uma._kernels._indices import compact_indices
from nvalchemi_models.models.uma._kernels._prepared import (
    TensorGuard,
    custom_op_guard_state,
    finish_grouped_linear_preparation,
    validate_block_k,
)
from nvalchemi_models.models.uma._kernels.post_reduce_layout import (
    PostReduceLayout,
    make_post_reduce_layout,
)
from nvalchemi_models.models.uma._kernels.spec import (
    UMA_S,
    UMASpec,
    canonicalize_uma_spec,
    get_uma_spec,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from nvalchemi_models.models.uma._kernels.conv1 import PreparedUMASConv1


_UMA_S_LAYOUT = make_post_reduce_layout(UMA_S)

# Retain the established UMA-S constants as compatibility aliases. Generic
# preparation and shape validation below derive their values from ``UMASpec``.
CHANNELS = UMA_S.sphere_channels
ANGULAR_ROWS = UMA_S.full_rows
SOURCE_WIDTH = ANGULAR_ROWS * CHANNELS
WIGNER_WIDTH = UMA_S.compact_wigner_width
AGGREGATE_BLOCKS = _UMA_S_LAYOUT.logical_path_count
AGGREGATE_WIDTH = AGGREGATE_BLOCKS * UMA_S.hidden_channels
CONV1_INPUT_WIDTHS = UMA_S.conv1_input_widths
CONV1_ACTIVATED_WIDTH = UMA_S.conv1_activated_width
CONV1_AUXILIARY_WIDTH = UMA_S.conv1_auxiliary_width
CONV2_WIDTHS = UMA_S.conv2_input_widths
CONV2_BIAS_WIDTH = CONV2_WIDTHS[0]
POST_REDUCE_PHYSICAL_PATHS = _UMA_S_LAYOUT.physical_path_count
POST_REDUCE_LOGICAL_PATHS = _UMA_S_LAYOUT.logical_path_count
DEFAULT_POST_REDUCE_BLOCK_K = 32
DEFAULT_POST_REDUCE_BACKWARD_BLOCK_K = 32
DEFAULT_POST_REDUCE_FORWARD_CTA_CAP_PER_SM: CTACapPerSM = 1
DEFAULT_POST_REDUCE_BACKWARD_CTA_CAP_PER_SM: CTACapPerSM = 1
POST_REDUCE_BACKEND = "bf16x6_post_reduce_conv2_rs_bn128"

# This private compatibility table is now generated from the canonical layout.
_POST_REDUCE_Q_PATHS = tuple(
    tuple(
        (
            mapping.matrix_order,
            mapping.matrix_output_block,
            mapping.matrix_input_blocks,
        )
        for mapping in degree.q_mappings
    )
    for degree in _UMA_S_LAYOUT.degrees
)


def _source_width(spec: UMASpec) -> int:
    return spec.full_rows * spec.sphere_channels


def _aggregate_width(spec: UMASpec, layout: PostReduceLayout) -> int:
    return layout.logical_path_count * spec.hidden_channels


def _validate_boundary_address_ranges(
    *, edges: int | torch.SymInt, nodes: int | torch.SymInt, spec: UMASpec
) -> None:
    """Apply the shared flattened-address ABI to concrete edge and node shapes."""
    # Activated rows are the widest edge buffer in either registered layout.
    # Keep symbolic fake shapes traceable; the real body checks concrete sizes.
    if isinstance(edges, int):
        validate_flattened_address_range(
            rows=edges, width=spec.conv1_activated_width, name="activated"
        )
    if isinstance(nodes, int):
        validate_flattened_address_range(
            rows=nodes,
            width=max(_source_width(spec), _aggregate_width(spec, make_post_reduce_layout(spec))),
            name="aggregates",
        )


def _validate_cuda_tensor(
    tensor: Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    shape: tuple[Any, ...],
    device: torch.device,
) -> None:
    if tensor.device != device or tensor.device.type != "cuda":
        raise ValueError(f"{name} must share the prepared CUDA device")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {list(shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_boundary_inputs(
    m0: Tensor,
    m1: Tensor,
    m2: Tensor,
    wigner: Tensor,
    target_row_ptr: Tensor,
    prepared_device: torch.device,
    spec: UMASpec,
) -> None:
    edges = m0.shape[0]
    for name, tensor, width in zip(
        ("m0", "m1", "m2"),
        (m0, m1, m2),
        spec.conv1_input_widths,
        strict=True,
    ):
        _validate_cuda_tensor(
            tensor,
            name=name,
            dtype=torch.float32,
            shape=(edges, width),
            device=prepared_device,
        )
    _validate_cuda_tensor(
        wigner,
        name="wigner",
        dtype=torch.float32,
        shape=(edges, spec.compact_wigner_width),
        device=prepared_device,
    )
    if (
        target_row_ptr.device != prepared_device
        or target_row_ptr.dtype != torch.int32
        or target_row_ptr.ndim != 1
        or target_row_ptr.shape[0] < 2
        or not target_row_ptr.is_contiguous()
    ):
        raise ValueError(
            "target_row_ptr must be a contiguous CUDA int32 tensor with at least two boundaries"
        )


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_bf16x6_post_reduce_boundary",
    mutates_args=(),
    device_types="cuda",
)
def _post_reduce_boundary_op(
    m0: Tensor,
    m1: Tensor,
    m2: Tensor,
    wigner: Tensor,
    target_row_ptr: Tensor,
    edge_tiles: Tensor | None,
    node_tiles: Tensor | None,
    conv1_forward_big: Tensor,
    conv1_forward_small: Tensor,
    conv1_backward_big: Tensor,
    conv1_backward_small: Tensor,
    conv1_bias: Tensor,
    node_forward_big: Tensor,
    node_forward_small: Tensor,
    node_forward_work: Tensor,
    node_backward_big: Tensor,
    node_backward_small: Tensor,
    node_backward_work: Tensor,
    conv2_bias: Tensor,
    spec_key: str,
    route_count: int,
    node_groups_per_route: int,
    node_scheduler_policy: str,
    conv1_block_k: int,
    conv1_scheduler_policy: str,
    conv1_forward_cta_cap_per_sm: int,
    conv1_backward_cta_cap_per_sm: int,
    node_block_k: int,
    node_backward_block_k: int,
    node_forward_max_contributions: int,
    node_backward_max_contributions: int,
    node_forward_cta_cap_per_sm: int,
    node_backward_cta_cap_per_sm: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    native_forward: Tensor | None = None,
    native_backward_big: Tensor | None = None,
    native_backward_small: Tensor | None = None,
    row_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run Conv1, target aggregation, node Conv2, and reduced bias."""
    target_row_ptr = compact_indices(target_row_ptr, name="target_row_ptr")
    del conv1_backward_big, conv1_backward_small
    del native_backward_big, native_backward_small
    del conv1_backward_cta_cap_per_sm
    del node_backward_big, node_backward_small, node_backward_work
    del node_backward_block_k, node_backward_max_contributions
    del node_backward_cta_cap_per_sm
    check_guard_versions(guard_tensors, guard_sentinels)
    spec = get_uma_spec(spec_key)
    _validate_boundary_inputs(
        m0,
        m1,
        m2,
        wigner,
        target_row_ptr,
        conv1_forward_big.device,
        spec,
    )
    nodes = target_row_ptr.shape[0] - 1
    _validate_boundary_address_ranges(edges=m0.shape[0], nodes=nodes, spec=spec)

    # Keep CuTe optional when importing nvalchemi_models.
    from nvalchemi_models.models.uma._kernels._prepared import (
        run_prepared_direction as run_direction,
    )
    from nvalchemi_models.models.uma._kernels.common.post_reduce_forward import (
        add_reduced_bias_,
        run_target_aggregation,
    )
    from nvalchemi_models.models.uma._kernels.dispatch import (
        run_conv1_forward,
    )

    activated, auxiliary = run_conv1_forward(
        m0.detach(),
        m1.detach(),
        m2.detach(),
        conv1_forward_big,
        conv1_forward_small,
        conv1_bias,
        spec=spec,
        block_k=conv1_block_k,
        scheduler_policy=decode_scheduler_policy(conv1_scheduler_policy),
        forward_cta_cap_per_sm=conv1_forward_cta_cap_per_sm,
        row_tiles=edge_tiles,
        route_count=route_count,
        native_forward=native_forward,
        row_scale=row_scale,
    )
    aggregates, bias_scales = run_target_aggregation(
        activated,
        wigner.detach(),
        target_row_ptr.detach(),
        spec=spec,
    )
    node = run_direction(
        aggregates,
        node_forward_big,
        node_forward_small,
        node_forward_work,
        block_k=node_block_k,
        max_contributions=node_forward_max_contributions,
        output_width=_source_width(spec),
        scheduler_policy=decode_scheduler_policy(node_scheduler_policy),
        cta_cap_per_sm=node_forward_cta_cap_per_sm,
        row_tiles=node_tiles,
        route_count=route_count,
        groups_per_route=node_groups_per_route,
    )
    add_reduced_bias_(node, bias_scales, conv2_bias, spec=spec)
    return (
        node.view(nodes, spec.full_rows, spec.sphere_channels),
        activated,
        auxiliary,
    )


@_post_reduce_boundary_op.register_fake
def _fake_post_reduce_boundary(
    m0: Tensor,
    m1: Tensor,
    m2: Tensor,
    wigner: Tensor,
    target_row_ptr: Tensor,
    edge_tiles: Tensor | None,
    node_tiles: Tensor | None,
    conv1_forward_big: Tensor,
    conv1_forward_small: Tensor,
    conv1_backward_big: Tensor,
    conv1_backward_small: Tensor,
    conv1_bias: Tensor,
    node_forward_big: Tensor,
    node_forward_small: Tensor,
    node_forward_work: Tensor,
    node_backward_big: Tensor,
    node_backward_small: Tensor,
    node_backward_work: Tensor,
    conv2_bias: Tensor,
    spec_key: str,
    route_count: int,
    node_groups_per_route: int,
    node_scheduler_policy: str,
    conv1_block_k: int,
    conv1_scheduler_policy: str,
    conv1_forward_cta_cap_per_sm: int,
    conv1_backward_cta_cap_per_sm: int,
    node_block_k: int,
    node_backward_block_k: int,
    node_forward_max_contributions: int,
    node_backward_max_contributions: int,
    node_forward_cta_cap_per_sm: int,
    node_backward_cta_cap_per_sm: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    native_forward: Tensor | None = None,
    native_backward_big: Tensor | None = None,
    native_backward_small: Tensor | None = None,
    row_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    del m1, m2, wigner, edge_tiles, node_tiles
    del conv1_forward_big, conv1_forward_small
    del conv1_backward_big, conv1_backward_small, conv1_bias
    del node_forward_big, node_forward_small, node_forward_work
    del node_backward_big, node_backward_small, node_backward_work, conv2_bias
    del route_count, node_groups_per_route, node_scheduler_policy
    del conv1_block_k, conv1_scheduler_policy
    del conv1_forward_cta_cap_per_sm, conv1_backward_cta_cap_per_sm
    del node_block_k, node_backward_block_k
    del node_forward_max_contributions, node_backward_max_contributions
    del node_forward_cta_cap_per_sm, node_backward_cta_cap_per_sm
    del guard_tensors, guard_sentinels
    del native_forward, native_backward_big, native_backward_small
    spec = get_uma_spec(spec_key)
    edges = m0.shape[0]
    nodes = target_row_ptr.shape[0] - 1
    _validate_boundary_address_ranges(edges=edges, nodes=nodes, spec=spec)
    return (
        m0.new_empty((nodes, spec.full_rows, spec.sphere_channels)),
        m0.new_empty((edges, spec.conv1_activated_width)),
        m0.new_empty((edges, spec.conv1_auxiliary_width)),
    )


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_bf16x6_post_reduce_boundary_backward",
    mutates_args=(),
    device_types="cuda",
)
def _post_reduce_boundary_backward_op(
    grad_node: Tensor,
    activated: Tensor,
    auxiliary: Tensor,
    wigner: Tensor,
    target_row_ptr: Tensor,
    edge_tiles: Tensor | None,
    node_tiles: Tensor | None,
    conv1_backward_big: Tensor,
    conv1_backward_small: Tensor,
    node_backward_big: Tensor,
    node_backward_small: Tensor,
    node_backward_work: Tensor,
    conv2_bias: Tensor,
    spec_key: str,
    route_count: int,
    node_groups_per_route: int,
    node_scheduler_policy: str,
    conv1_block_k: int,
    conv1_scheduler_policy: str,
    conv1_backward_cta_cap_per_sm: int,
    node_backward_block_k: int,
    node_backward_max_contributions: int,
    node_backward_cta_cap_per_sm: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    native_backward_big: Tensor | None = None,
    native_backward_small: Tensor | None = None,
    row_scaled: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run the matched node dX, target/gate adjoint, and direct Conv1 dX."""
    target_row_ptr = compact_indices(target_row_ptr, name="target_row_ptr")
    check_guard_versions(guard_tensors, guard_sentinels)
    spec = get_uma_spec(spec_key)
    layout = make_post_reduce_layout(spec)
    edges = activated.shape[0]
    nodes = target_row_ptr.shape[0] - 1
    device = conv1_backward_big.device
    for name, tensor, shape in (
        (
            "grad_node",
            grad_node,
            (nodes, spec.full_rows, spec.sphere_channels),
        ),
        ("activated", activated, (edges, spec.conv1_activated_width)),
        ("auxiliary", auxiliary, (edges, spec.conv1_auxiliary_width)),
        ("wigner", wigner, (edges, spec.compact_wigner_width)),
    ):
        _validate_cuda_tensor(
            tensor,
            name=name,
            dtype=torch.float32,
            shape=shape,
            device=device,
        )
    _validate_boundary_address_ranges(edges=edges, nodes=nodes, spec=spec)

    # Match the forward path while leaving CuTe an optional lazy dependency.
    from nvalchemi_models.models.uma._kernels._prepared import (
        run_prepared_direction as run_direction,
    )
    from nvalchemi_models.models.uma._kernels.common.post_reduce_backward import (
        run_fused_target_gate_backward,
    )
    from nvalchemi_models.models.uma._kernels.dispatch import (
        run_conv1_dx_out,
    )

    grad_aggregates = run_direction(
        grad_node.view(nodes, _source_width(spec)).contiguous(),
        node_backward_big,
        node_backward_small,
        node_backward_work,
        block_k=node_backward_block_k,
        max_contributions=node_backward_max_contributions,
        output_width=_aggregate_width(spec, layout),
        scheduler_policy=decode_scheduler_policy(node_scheduler_policy),
        cta_cap_per_sm=node_backward_cta_cap_per_sm,
        row_tiles=node_tiles,
        route_count=route_count,
        groups_per_route=node_groups_per_route,
    )
    row_scale = torch.empty((edges,), dtype=torch.float32, device=device) if row_scaled else None
    raw0, raw1, raw2, grad_wigner = run_fused_target_gate_backward(
        grad_aggregates,
        grad_node,
        activated,
        conv2_bias,
        wigner,
        target_row_ptr,
        auxiliary,
        spec=spec,
        row_scale=row_scale,
    )

    # GateActivation's adjoint is already fused above; invoke only Conv1 dX.
    dm0 = raw0.new_empty((edges, spec.conv1_input_widths[0]))
    dm1 = raw1.new_empty((edges, spec.conv1_input_widths[1]))
    dm2 = raw2.new_empty((edges, spec.conv1_input_widths[2]))
    run_conv1_dx_out(
        raw0,
        raw1,
        raw2,
        conv1_backward_big,
        conv1_backward_small,
        dm0,
        dm1,
        dm2,
        spec=spec,
        block_k=conv1_block_k,
        scheduler_policy=decode_scheduler_policy(conv1_scheduler_policy),
        backward_cta_cap_per_sm=conv1_backward_cta_cap_per_sm,
        row_tiles=edge_tiles,
        route_count=route_count,
        native_backward_big=native_backward_big,
        native_backward_small=native_backward_small,
        row_scale=row_scale,
    )
    return dm0, dm1, dm2, grad_wigner


@_post_reduce_boundary_backward_op.register_fake
def _fake_post_reduce_boundary_backward(
    grad_node: Tensor,
    activated: Tensor,
    auxiliary: Tensor,
    wigner: Tensor,
    target_row_ptr: Tensor,
    edge_tiles: Tensor | None,
    node_tiles: Tensor | None,
    conv1_backward_big: Tensor,
    conv1_backward_small: Tensor,
    node_backward_big: Tensor,
    node_backward_small: Tensor,
    node_backward_work: Tensor,
    conv2_bias: Tensor,
    spec_key: str,
    route_count: int,
    node_groups_per_route: int,
    node_scheduler_policy: str,
    conv1_block_k: int,
    conv1_scheduler_policy: str,
    conv1_backward_cta_cap_per_sm: int,
    node_backward_block_k: int,
    node_backward_max_contributions: int,
    node_backward_cta_cap_per_sm: int,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
    native_backward_big: Tensor | None = None,
    native_backward_small: Tensor | None = None,
    row_scaled: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    del grad_node, auxiliary, edge_tiles, node_tiles
    del conv1_backward_big, conv1_backward_small
    del node_backward_big, node_backward_small, node_backward_work, conv2_bias
    del route_count, node_groups_per_route, node_scheduler_policy
    del conv1_block_k, conv1_scheduler_policy, conv1_backward_cta_cap_per_sm
    del node_backward_block_k, node_backward_max_contributions
    del node_backward_cta_cap_per_sm, guard_tensors, guard_sentinels
    del native_backward_big, native_backward_small
    spec = get_uma_spec(spec_key)
    edges = activated.shape[0]
    _validate_boundary_address_ranges(edges=edges, nodes=target_row_ptr.shape[0] - 1, spec=spec)
    return (
        activated.new_empty((edges, spec.conv1_input_widths[0])),
        activated.new_empty((edges, spec.conv1_input_widths[1])),
        activated.new_empty((edges, spec.conv1_input_widths[2])),
        wigner.new_empty(wigner.shape),
    )


def _setup_post_reduce_context(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[Tensor, Tensor, Tensor],
) -> None:
    (
        _m0,
        _m1,
        _m2,
        wigner,
        target_row_ptr,
        edge_tiles,
        node_tiles,
        _conv1_forward_big,
        _conv1_forward_small,
        conv1_backward_big,
        conv1_backward_small,
        _conv1_bias,
        _node_forward_big,
        _node_forward_small,
        _node_forward_work,
        node_backward_big,
        node_backward_small,
        node_backward_work,
        conv2_bias,
        spec_key,
        route_count,
        node_groups_per_route,
        node_scheduler_policy,
        conv1_block_k,
        conv1_scheduler_policy,
        _conv1_forward_cta_cap_per_sm,
        conv1_backward_cta_cap_per_sm,
        _node_block_k,
        node_backward_block_k,
        _node_forward_max_contributions,
        node_backward_max_contributions,
        _node_forward_cta_cap_per_sm,
        node_backward_cta_cap_per_sm,
        guard_tensors,
        guard_sentinels,
        _native_forward,
        native_backward_big,
        native_backward_small,
        row_scale,
    ) = inputs
    _node, activated, auxiliary = output
    saved = [
        activated,
        auxiliary,
        wigner,
        target_row_ptr,
        conv1_backward_big,
        conv1_backward_small,
        node_backward_big,
        node_backward_small,
        node_backward_work,
        conv2_bias,
    ]
    ctx.row_scaled = row_scale is not None
    ctx.has_edge_tiles = edge_tiles is not None
    ctx.has_node_tiles = node_tiles is not None
    if edge_tiles is not None:
        saved.append(edge_tiles)
    if node_tiles is not None:
        saved.append(node_tiles)
    ctx.has_native_weights = native_backward_big is not None and native_backward_small is not None
    if ctx.has_native_weights:
        saved.extend((native_backward_big, native_backward_small))
    ctx.save_for_backward(*saved, *guard_tensors, *guard_sentinels)
    ctx.mark_non_differentiable(activated, auxiliary)
    ctx.set_materialize_grads(False)
    ctx.spec_key = spec_key
    ctx.route_count = route_count
    ctx.node_groups_per_route = node_groups_per_route
    ctx.node_scheduler_policy = node_scheduler_policy
    ctx.conv1_block_k = conv1_block_k
    ctx.conv1_scheduler_policy = conv1_scheduler_policy
    ctx.conv1_backward_cta_cap_per_sm = conv1_backward_cta_cap_per_sm
    ctx.node_backward_block_k = node_backward_block_k
    ctx.node_backward_max_contributions = node_backward_max_contributions
    ctx.node_backward_cta_cap_per_sm = node_backward_cta_cap_per_sm
    ctx.guard_count = len(guard_tensors)


def _post_reduce_autograd_backward(
    ctx: Any,
    grad_node: Tensor | None,
    _grad_activated: Tensor | None,
    _grad_auxiliary: Tensor | None,
) -> tuple[Any, ...]:
    if grad_node is None:
        return (
            (None,) * 33
            + (
                [None] * ctx.guard_count,
                [None] * ctx.guard_count,
            )
            + (None,) * 4
        )
    if torch.is_grad_enabled():
        raise RuntimeError("the UMA post-reduction boundary is first-derivative-only")

    saved = ctx.saved_tensors
    (
        activated,
        auxiliary,
        wigner,
        target_row_ptr,
        conv1_backward_big,
        conv1_backward_small,
        node_backward_big,
        node_backward_small,
        node_backward_work,
        conv2_bias,
    ) = saved[:10]
    guard_begin = 10
    edge_tiles = None
    node_tiles = None
    if ctx.has_edge_tiles:
        edge_tiles = saved[guard_begin]
        guard_begin += 1
    if ctx.has_node_tiles:
        node_tiles = saved[guard_begin]
        guard_begin += 1
    native_backward_big = native_backward_small = None
    if ctx.has_native_weights:
        native_backward_big, native_backward_small = saved[guard_begin : guard_begin + 2]
        guard_begin += 2
    guard_end = guard_begin + ctx.guard_count
    guard_tensors = list(saved[guard_begin:guard_end])
    guard_sentinels = list(saved[guard_end:])
    dm0, dm1, dm2, grad_wigner = _post_reduce_boundary_backward_op(
        grad_node.contiguous(),
        activated,
        auxiliary,
        wigner,
        target_row_ptr,
        edge_tiles,
        node_tiles,
        conv1_backward_big,
        conv1_backward_small,
        node_backward_big,
        node_backward_small,
        node_backward_work,
        conv2_bias,
        ctx.spec_key,
        ctx.route_count,
        ctx.node_groups_per_route,
        ctx.node_scheduler_policy,
        ctx.conv1_block_k,
        ctx.conv1_scheduler_policy,
        ctx.conv1_backward_cta_cap_per_sm,
        ctx.node_backward_block_k,
        ctx.node_backward_max_contributions,
        ctx.node_backward_cta_cap_per_sm,
        guard_tensors,
        guard_sentinels,
        native_backward_big,
        native_backward_small,
        ctx.row_scaled,
    )
    # Only the four runtime floating-point inputs are differentiable.
    return (
        (dm0, dm1, dm2, grad_wigner, None)
        + (None,) * 28
        + ([None] * ctx.guard_count, [None] * ctx.guard_count)
        + (None,) * 4
    )


_post_reduce_boundary_op.register_autograd(
    _post_reduce_autograd_backward,
    setup_context=_setup_post_reduce_context,
)


def _post_reduce_blocks_and_paths(
    matrices: Sequence[Tensor],
    layout: PostReduceLayout = _UMA_S_LAYOUT,
) -> tuple[tuple[Tensor, ...], tuple[GroupedLinearPath, ...]]:
    """Slice canonical Conv2 blocks and attach their logical irrep offsets."""
    matrices = tuple(matrices)
    expected_matrix_count = layout.spec.mmax + 1
    if len(matrices) != expected_matrix_count:
        raise ValueError(f"post-reduction Conv2 requires {expected_matrix_count} matrices")

    blocks: list[Tensor] = []
    paths: list[GroupedLinearPath] = []
    input_channels = layout.spec.hidden_channels
    output_channels = layout.spec.sphere_channels
    for physical_path in layout.physical_paths:
        matrix = matrices[physical_path.matrix_order]
        input_start = physical_path.matrix_input_block * input_channels
        output_start = physical_path.matrix_output_block * output_channels
        blocks.append(
            matrix[
                ...,
                input_start : input_start + input_channels,
                output_start : output_start + output_channels,
            ]
        )
        paths.append(
            GroupedLinearPath(
                input_offset=physical_path.logical_offset * input_channels,
                output_offset=physical_path.output_row_offset * output_channels,
                repeat_count=physical_path.irrep_dim,
            )
        )
    if (
        len(blocks) != layout.physical_path_count
        or sum(path.repeat_count for path in paths) != layout.logical_path_count
    ):
        raise RuntimeError("post-reduce Conv2 paths disagree with the layout")
    return tuple(blocks), tuple(paths)


@dataclass(frozen=True, slots=True)
class PreparedUMASPostReduceConv2:
    """Frozen node-scale Conv2 plan and its reduced m=0 bias."""

    spec: UMASpec
    layout: PostReduceLayout = field(repr=False)
    _node_plan: PreparedGroupedLinear = field(repr=False)
    _bias: Tensor = field(repr=False)
    _bias_guards: tuple[TensorGuard, ...] = field(repr=False)

    def __post_init__(self) -> None:
        """Validate the prepared model geometry and layout."""
        if self.layout.spec.cache_key != self.spec.cache_key:
            raise ValueError("post-reduce layout and plan spec must match")

    @property
    def backend(self) -> str:
        """Return the backend metadata for this kernel contract."""
        return POST_REDUCE_BACKEND

    @property
    def block_k(self) -> int:
        """Return the block k metadata for this kernel contract."""
        return self._node_plan.block_k

    @property
    def route_count(self) -> int:
        """Return the route count metadata for this kernel contract."""
        return self._node_plan.route_count

    def prepare_route_schedule(
        self,
        row_ptr: Tensor,
        system_to_route: Tensor,
        *,
        rows: int | torch.SymInt,
        row_capacity: int | torch.SymInt | None = None,
    ) -> PreparedRouteSchedule:
        """Build this plan's node schedule from per-system node offsets and route IDs."""
        return build_route_row_schedule_device(
            row_ptr,
            system_to_route,
            rows=rows,
            row_capacity=rows if row_capacity is None else row_capacity,
            route_count=self.route_count,
        )

    @property
    def backward_block_k(self) -> int:
        """Return the backward block k metadata for this kernel contract."""
        return self._node_plan.backward_block_k

    @property
    def forward_cta_cap_per_sm(self) -> CTACapPerSM:
        """Return the forward cta cap per sm metadata for this kernel contract."""
        return self._node_plan.forward_cta_cap_per_sm

    @property
    def backward_cta_cap_per_sm(self) -> CTACapPerSM:
        """Return the backward cta cap per sm metadata for this kernel contract."""
        return self._node_plan.backward_cta_cap_per_sm

    @property
    def boundary_available(self) -> bool:
        """Whether matched generated forward/backward kernels exist."""
        return True

    @property
    def forward_available(self) -> bool:
        """Whether the generated forward visitor exists for this plan."""
        return True

    @property
    def backward_available(self) -> bool:
        """Whether the matching generated backward visitor exists."""
        return True

    def _check_prepared(self) -> None:
        self._node_plan.check()
        for guard in self._bias_guards:
            guard.check()

    def run_boundary(
        self,
        conv1_plan: PreparedUMASConv1,
        m0: Tensor,
        m1: Tensor,
        m2: Tensor,
        wigner: Tensor,
        target_row_ptr: Tensor,
        *,
        edge_tiles: PreparedRouteSchedule | None = None,
        node_tiles: PreparedRouteSchedule | None = None,
        row_scale: Tensor | None = None,
    ) -> Tensor:
        """Run the compiler-visible matched forward/backward boundary."""
        target_row_ptr = compact_indices(target_row_ptr, name="target_row_ptr")
        from nvalchemi_models.models.uma._kernels.conv1 import (
            PreparedUMASConv1,
        )

        if not isinstance(conv1_plan, PreparedUMASConv1):
            raise TypeError("post-reduction Conv2 requires a prepared Conv1 plan")
        conv1_spec = getattr(conv1_plan, "spec", None)
        if isinstance(conv1_spec, UMASpec) and (conv1_spec.cache_key != self.spec.cache_key):
            raise ValueError("Conv1 and post-reduction Conv2 specs must match")
        if conv1_plan.route_count != self.route_count:
            raise ValueError("Conv1 and post-reduction Conv2 routes must match")
        edge_tiles, edge_guards, edge_sentinels = conv1_plan.family_route_state(
            edge_tiles, rows=m0.shape[0]
        )
        node_plan = self._node_plan
        conv1 = conv1_plan.family_operands
        node_operands = node_plan.operands(node_tiles)
        node_guards, node_sentinels = [], []
        if node_tiles is not None:
            if not isinstance(node_tiles, PreparedRouteSchedule):
                raise TypeError("node_tiles must be a PreparedRouteSchedule")
            if node_tiles.rows != target_row_ptr.shape[0] - 1:
                raise ValueError("node schedule row count does not match the call")
            if (
                node_tiles.route_count != node_plan.route_count
                or node_tiles.device != node_operands.forward_big.device
                or node_tiles.tile_rows != 64
            ):
                raise ValueError("node schedule must match the shared grouped plan")
            if not is_compiler_visible_tracing():
                node_tiles.check()
            route = node_tiles.operands()
            table, sentinel = route.table, route.version_sentinel
            node_guards, node_sentinels = [table], [sentinel]
            node_tiles = table
        elif node_plan.route_count > 1:
            raise ValueError("multiple routes require a non-empty row schedule")
        if not is_compiler_visible_tracing():
            conv1_plan._check_prepared()
            self._check_prepared()

        guard_tensors, guard_sentinels = custom_op_guard_state(
            conv1.weights.source_guards,
            conv1.weights.derived_guards,
            conv1.bias_guards,
            conv1.native_guards,
            self._bias_guards,
        )
        guard_tensors.extend(node_operands.guard_tensors)
        guard_sentinels.extend(node_operands.guard_sentinels)
        guard_tensors.extend(edge_guards + node_guards)
        guard_sentinels.extend(edge_sentinels + node_sentinels)
        node, _activated, _auxiliary = _post_reduce_boundary_op(
            m0,
            m1,
            m2,
            wigner,
            target_row_ptr,
            edge_tiles,
            node_tiles,
            conv1.weights.forward_big,
            conv1.weights.forward_small,
            conv1.weights.backward_big,
            conv1.weights.backward_small,
            conv1.bias,
            node_operands.forward_big,
            node_operands.forward_small,
            node_operands.forward_work,
            node_operands.backward_big,
            node_operands.backward_small,
            node_operands.backward_work,
            self._bias,
            self.spec.key,
            self.route_count,
            node_plan.groups_per_route,
            "" if node_plan.scheduler_policy is None else node_plan.scheduler_policy,
            conv1_plan.block_k,
            conv1_plan.scheduler_policy,
            conv1_plan.forward_cta_cap_per_sm,
            conv1_plan.backward_cta_cap_per_sm,
            node_plan.block_k,
            node_plan.backward_block_k,
            node_operands.forward_max_contributions,
            node_operands.backward_max_contributions,
            node_plan.forward_cta_cap_per_sm,
            node_plan.backward_cta_cap_per_sm,
            guard_tensors,
            guard_sentinels,
            conv1.native_forward,
            conv1.native_backward_big,
            conv1.native_backward_small,
            row_scale,
        )
        return node


def prepare_uma_post_reduce_conv2(
    weights: Sequence[Tensor],
    bias: Tensor,
    *,
    spec: UMASpec = UMA_S,
    block_k: int = DEFAULT_POST_REDUCE_BLOCK_K,
    backward_block_k: int = DEFAULT_POST_REDUCE_BACKWARD_BLOCK_K,
    forward_cta_cap_per_sm: CTACapPerSM = DEFAULT_POST_REDUCE_FORWARD_CTA_CAP_PER_SM,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_POST_REDUCE_BACKWARD_CTA_CAP_PER_SM,
    retain_source_guards: bool = True,
) -> PreparedUMASPostReduceConv2:
    """Prepare one spec-derived node-scale reordered Conv2 contraction.

    Weight packing, grouped-GEMM planning, and matched generated visitors
    support every registered layout.
    """
    spec = canonicalize_uma_spec(spec)
    layout = make_post_reduce_layout(spec)
    if isinstance(weights, Tensor):
        raise TypeError("weights must be a sequence of matrices")
    matrices = tuple(weights)
    expected_matrix_count = spec.mmax + 1
    if len(matrices) != expected_matrix_count:
        raise ValueError(f"post-reduction Conv2 requires {expected_matrix_count} matrices")
    if any(not isinstance(matrix, Tensor) for matrix in matrices):
        raise TypeError("every post-reduction Conv2 weight must be a torch.Tensor")
    expected_shapes = tuple(zip(spec.conv2_input_widths, spec.conv2_output_widths, strict=True))
    if any(matrix.ndim not in (2, 3) for matrix in matrices):
        raise ValueError("post-reduction Conv2 weights must be matrices or route banks")
    shapes = tuple(tuple(int(value) for value in matrix.shape[-2:]) for matrix in matrices)
    route_counts = tuple(1 if matrix.ndim == 2 else int(matrix.shape[0]) for matrix in matrices)
    if len(set(route_counts)) != 1 or route_counts[0] < 1:
        raise ValueError("every post-reduction Conv2 weight must contain the same routes")
    if shapes != expected_shapes:
        raise ValueError(
            f"post-reduction Conv2 weights must have shapes {expected_shapes}; found {shapes}"
        )
    block_k = validate_block_k(block_k)
    backward_block_k = validate_block_k(
        backward_block_k,
        name="backward_block_k",
    )
    if forward_cta_cap_per_sm != 1 or backward_cta_cap_per_sm != 1:
        raise ValueError("post-reduction Conv2 retains one CTA per SM")

    blocks, paths = _post_reduce_blocks_and_paths(matrices, layout)
    node_plan = finish_grouped_linear_preparation(
        blocks,
        paths,
        _aggregate_width(spec, layout),
        _source_width(spec),
        block_k,
        backward_block_k,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
        scheduler_policy=None if route_counts[0] == 1 else "balanced",
        guard_sources=matrices,
        retain_source_guards=retain_source_guards,
    )

    if not isinstance(bias, Tensor):
        raise TypeError("bias must be a torch.Tensor")
    bias_width = spec.conv2_output_widths[0]
    if (
        bias.device.type != "cuda"
        or bias.device != node_plan.operands().forward_big.device
        or bias.dtype != torch.float32
        or bias.shape != (bias_width,)
        or bias.requires_grad
    ):
        raise ValueError(
            f"post-reduction Conv2 bias must be frozen CUDA float32 with shape [{bias_width}]"
        )
    source_bias_guard = TensorGuard.capture("source Conv2 bias", bias)
    packed_bias = bias.clone(memory_format=torch.contiguous_format)
    packed_bias_guard = TensorGuard.capture("packed Conv2 bias", packed_bias)
    source_bias_guard.check()
    bias_guards = (
        (source_bias_guard, packed_bias_guard) if retain_source_guards else (packed_bias_guard,)
    )
    return PreparedUMASPostReduceConv2(
        spec=spec,
        layout=layout,
        _node_plan=node_plan,
        _bias=packed_bias,
        _bias_guards=bias_guards,
    )


def prepare_uma_s_post_reduce_conv2(
    weights: Sequence[Tensor],
    bias: Tensor,
    *,
    block_k: int = DEFAULT_POST_REDUCE_BLOCK_K,
    backward_block_k: int = DEFAULT_POST_REDUCE_BACKWARD_BLOCK_K,
    forward_cta_cap_per_sm: CTACapPerSM = DEFAULT_POST_REDUCE_FORWARD_CTA_CAP_PER_SM,
    backward_cta_cap_per_sm: CTACapPerSM = DEFAULT_POST_REDUCE_BACKWARD_CTA_CAP_PER_SM,
) -> PreparedUMASPostReduceConv2:
    """Compatibility wrapper for the retained UMA-S 29/111 contraction."""
    return prepare_uma_post_reduce_conv2(
        weights,
        bias,
        spec=UMA_S,
        block_k=block_k,
        backward_block_k=backward_block_k,
        forward_cta_cap_per_sm=forward_cta_cap_per_sm,
        backward_cta_cap_per_sm=backward_cta_cap_per_sm,
    )


__all__ = [
    "AGGREGATE_BLOCKS",
    "AGGREGATE_WIDTH",
    "ANGULAR_ROWS",
    "CHANNELS",
    "DEFAULT_POST_REDUCE_BACKWARD_BLOCK_K",
    "DEFAULT_POST_REDUCE_BACKWARD_CTA_CAP_PER_SM",
    "DEFAULT_POST_REDUCE_BLOCK_K",
    "DEFAULT_POST_REDUCE_FORWARD_CTA_CAP_PER_SM",
    "POST_REDUCE_BACKEND",
    "POST_REDUCE_LOGICAL_PATHS",
    "POST_REDUCE_PHYSICAL_PATHS",
    "SOURCE_WIDTH",
    "WIGNER_WIDTH",
    "PreparedUMASPostReduceConv2",
    "prepare_uma_post_reduce_conv2",
    "prepare_uma_s_post_reduce_conv2",
]
