# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for the opaque post-reduce grouped-GEMM address contract."""

from __future__ import annotations

import inspect

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from nvalchemi_models.models.uma._kernels.post_reduce import (
    _fake_post_reduce_boundary,
    _fake_post_reduce_boundary_backward,
    _post_reduce_boundary_backward_op,
    _post_reduce_boundary_op,
)
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S, UMASpec


def _call_boundary(
    monkeypatch: pytest.MonkeyPatch,
    spec: UMASpec,
    nodes: int,
    direction: str,
    route_count: int,
    *,
    edges: int = 2,
    implementation: str = "real",
    symbolic: bool = False,
    reject_native: bool = False,
    native_weights: bool = False,
    row_scaled: bool = False,
) -> None:
    """Run a boundary body with metadata-only tensors and native launch stubs."""
    aggregate_width = spec.post_reduce_logical_paths * spec.hidden_channels
    source_width = spec.full_rows * spec.sphere_channels
    calls = []

    def reached(name):
        if reject_native:
            pytest.fail(f"unsafe post-reduce shape reached {name}")
        calls.append(name)

    with FakeTensorMode(shape_env=ShapeEnv() if symbolic else None) as mode:
        if symbolic:
            nodes = mode.shape_env.create_unbacked_symint()
            edges = mode.shape_env.create_unbacked_symint()

        def fake(shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device="cuda:0")

        activated = fake((edges, spec.conv1_activated_width))
        auxiliary = fake((edges, spec.conv1_auxiliary_width))
        wigner = fake((edges, spec.compact_wigner_width))
        row_scale = fake((edges,)) if row_scaled else None
        backward_scales = []

        def conv1(*args, **kwargs):
            reached("conv1")
            assert (kwargs["native_forward"] is not None) == native_weights
            assert kwargs["row_scale"] is row_scale
            return activated, auxiliary

        def aggregate(*args, **kwargs):
            reached("aggregate")
            return fake((nodes, aggregate_width)), fake((nodes, spec.full_rows))

        def grouped(source, *args, output_width, **kwargs):
            reached("grouped")
            expected_widths = (
                (aggregate_width, source_width)
                if direction == "forward"
                else (source_width, aggregate_width)
            )
            assert (source.shape[1], output_width) == expected_widths
            assert source.shape[0] == nodes
            assert kwargs["route_count"] == route_count
            assert (kwargs["row_tiles"] is None) == (route_count == 1)
            return fake((nodes, output_width))

        def bias(*args, **kwargs):
            reached("bias")

        def target_backward(*args, **kwargs):
            reached("target_backward")
            scale = kwargs["row_scale"]
            assert (scale is not None) == row_scaled
            if scale is not None:
                assert scale.shape == (edges,)
                assert scale.dtype == torch.float32 and scale.device == activated.device
                assert not scale.requires_grad
                assert scale is not row_scale  # The adjoint owns its scale buffer.
            backward_scales.append(scale)
            return (
                *(fake((edges, width)) for width in spec.conv1_raw_output_widths),
                wigner,
            )

        def conv1_dx(*args, **kwargs):
            reached("conv1_dx")
            assert len(backward_scales) == 1
            assert kwargs["row_scale"] is backward_scales[0]
            assert (kwargs["native_backward_big"] is not None) == native_weights
            assert (kwargs["native_backward_small"] is not None) == native_weights

        replacements = {
            "nvalchemi_models.models.uma._kernels.dispatch.run_conv1_forward": conv1,
            "nvalchemi_models.models.uma._kernels.common.post_reduce_forward.run_target_aggregation": aggregate,
            "nvalchemi_models.models.uma._kernels._prepared.run_prepared_direction": grouped,
            "nvalchemi_models.models.uma._kernels.common.post_reduce_forward.add_reduced_bias_": bias,
            "nvalchemi_models.models.uma._kernels.common.post_reduce_backward.run_fused_target_gate_backward": target_backward,
            "nvalchemi_models.models.uma._kernels.dispatch.run_conv1_dx_out": conv1_dx,
        }
        for target, replacement in replacements.items():
            monkeypatch.setattr(target, replacement)

        conv_big = fake((route_count * spec.conv1_packed_weight_blocks, 128, 128), torch.bfloat16)
        conv_small = fake(
            (2 * route_count * spec.conv1_packed_weight_blocks, 128, 128), torch.bfloat16
        )
        node_big = fake((route_count * spec.post_reduce_physical_paths, 128, 128), torch.bfloat16)
        node_small = fake(
            (2 * route_count * spec.post_reduce_physical_paths, 128, 128), torch.bfloat16
        )
        tiles = None if route_count == 1 else fake(((nodes + 63) // 64 + 1, 4), torch.int32)
        forward_max = max(spec.post_reduce_contribution_counts)
        values = {
            **{f"m{i}": fake((edges, width)) for i, width in enumerate(spec.conv1_input_widths)},
            "grad_node": fake((nodes, spec.full_rows, spec.sphere_channels)),
            "activated": activated,
            "auxiliary": auxiliary,
            "wigner": wigner,
            "target_row_ptr": fake((nodes + 1,), torch.long),
            "edge_tiles": None if route_count == 1 else fake((2, 4), torch.int32),
            "node_tiles": tiles,
            "conv1_forward_big": conv_big,
            "conv1_forward_small": conv_small,
            "conv1_backward_big": conv_big,
            "conv1_backward_small": conv_small,
            "conv1_bias": fake((spec.conv1_raw_output_widths[0],)),
            "node_forward_big": node_big,
            "node_forward_small": node_small,
            "node_forward_work": fake((spec.full_rows, 2 + 2 * forward_max), torch.int32),
            "node_backward_big": node_big,
            "node_backward_small": node_small,
            "node_backward_work": fake((spec.post_reduce_logical_paths, 4), torch.int32),
            "conv2_bias": fake((spec.conv2_output_widths[0],)),
            "spec_key": spec.key,
            "route_count": route_count,
            "node_groups_per_route": spec.post_reduce_physical_paths,
            "node_scheduler_policy": "balanced",
            "conv1_block_k": 32,
            "conv1_scheduler_policy": "balanced",
            "conv1_forward_cta_cap_per_sm": 2,
            "conv1_backward_cta_cap_per_sm": 2,
            "node_block_k": 32,
            "node_backward_block_k": 32,
            "node_forward_max_contributions": forward_max,
            "node_backward_max_contributions": 1,
            "node_forward_cta_cap_per_sm": 1,
            "node_backward_cta_cap_per_sm": 1,
            "guard_tensors": [],
            "guard_sentinels": [],
            "native_forward": fake((3 * conv_big.numel(),), torch.bfloat16)
            if native_weights
            else None,
            "native_backward_big": conv_big if native_weights else None,
            "native_backward_small": conv_small if native_weights else None,
            "row_scale": row_scale,
            "row_scaled": row_scaled,
        }
        bodies = {
            ("forward", "real"): _post_reduce_boundary_op._init_fn,
            ("backward", "real"): _post_reduce_boundary_backward_op._init_fn,
            ("forward", "fake"): _fake_post_reduce_boundary,
            ("backward", "fake"): _fake_post_reduce_boundary_backward,
        }
        body = bodies[direction, implementation]
        result = body(**{name: values[name] for name in inspect.signature(body).parameters})

        if direction == "forward":
            assert calls == (
                [] if implementation == "fake" else ["conv1", "aggregate", "grouped", "bias"]
            )
            assert result[0].shape == (nodes, spec.full_rows, spec.sphere_channels)
            assert result[1].shape == activated.shape
            assert result[2].shape == auxiliary.shape
            if implementation == "real":
                assert result[1] is activated
                assert result[2] is auxiliary
        else:
            assert calls == (
                [] if implementation == "fake" else ["grouped", "target_backward", "conv1_dx"]
            )
            assert tuple(tensor.shape for tensor in result[:3]) == tuple(
                (edges, width) for width in spec.conv1_input_widths
            )
            assert result[3].shape == wigner.shape
            if implementation == "real":
                assert result[3] is wigner


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("implementation", ["real", "fake"])
@pytest.mark.parametrize("route_count", [1, 2])
@pytest.mark.parametrize("row_scaled", [False, True])
def test_post_reduce_passes_immutable_conv1_packs(
    monkeypatch, direction, implementation, route_count, row_scaled
):
    _call_boundary(
        monkeypatch,
        UMA_S,
        3,
        direction,
        route_count,
        implementation=implementation,
        native_weights=True,
        row_scaled=row_scaled,
    )


@pytest.mark.parametrize(
    "spec,safe_nodes", [(UMA_S, 151146), (UMA_M, 22046)], ids=("uma-s", "uma-m")
)
@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("route_count", [1, 2])
@pytest.mark.parametrize("implementation", ["real", "fake"])
def test_post_reduce_rejects_first_unsafe_node_count_before_native_work(
    monkeypatch: pytest.MonkeyPatch,
    spec: UMASpec,
    safe_nodes: int,
    direction: str,
    route_count: int,
    implementation: str,
) -> None:
    with pytest.raises(ValueError, match="safe int32 flattened-address range"):
        _call_boundary(
            monkeypatch,
            spec,
            safe_nodes + 1,
            direction,
            route_count,
            implementation=implementation,
            reject_native=True,
        )


@pytest.mark.parametrize(
    "spec,safe_nodes", [(UMA_S, 151146), (UMA_M, 22046)], ids=("uma-s", "uma-m")
)
@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("route_count", [1, 2])
@pytest.mark.parametrize("implementation", ["real", "fake"])
@pytest.mark.parametrize("size", ["small", "largest_safe"])
def test_post_reduce_accepted_sizes_preserve_dispatch_path(
    monkeypatch: pytest.MonkeyPatch,
    spec: UMASpec,
    safe_nodes: int,
    direction: str,
    route_count: int,
    implementation: str,
    size: str,
) -> None:
    nodes = 3 if size == "small" else safe_nodes
    _call_boundary(monkeypatch, spec, nodes, direction, route_count, implementation=implementation)


@pytest.mark.parametrize(
    "spec,safe_edges", [(UMA_S, 1864135), (UMA_M, 883011)], ids=("uma-s", "uma-m")
)
@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("route_count", [1, 2])
@pytest.mark.parametrize("implementation", ["real", "fake"])
def test_post_reduce_rejects_first_unsafe_edge_count_before_native_work(
    monkeypatch: pytest.MonkeyPatch,
    spec: UMASpec,
    safe_edges: int,
    direction: str,
    route_count: int,
    implementation: str,
) -> None:
    with pytest.raises(ValueError, match="activated.*safe int32 flattened-address range"):
        _call_boundary(
            monkeypatch,
            spec,
            3,
            direction,
            route_count,
            edges=safe_edges + 1,
            implementation=implementation,
            reject_native=True,
        )


@pytest.mark.parametrize(
    "spec,safe_edges", [(UMA_S, 1864135), (UMA_M, 883011)], ids=("uma-s", "uma-m")
)
@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("route_count", [1, 2])
@pytest.mark.parametrize("implementation", ["real", "fake"])
def test_post_reduce_largest_safe_edge_count_preserves_dispatch_path(
    monkeypatch: pytest.MonkeyPatch,
    spec: UMASpec,
    safe_edges: int,
    direction: str,
    route_count: int,
    implementation: str,
) -> None:
    _call_boundary(
        monkeypatch,
        spec,
        3,
        direction,
        route_count,
        edges=safe_edges,
        implementation=implementation,
    )


@pytest.mark.parametrize("spec", [UMA_S, UMA_M], ids=("uma-s", "uma-m"))
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_post_reduce_fake_keeps_edge_and_node_dimensions_symbolic(
    monkeypatch: pytest.MonkeyPatch, spec: UMASpec, direction: str
) -> None:
    _call_boundary(
        monkeypatch, spec, 3, direction, 2, implementation="fake", symbolic=True, reject_native=True
    )
