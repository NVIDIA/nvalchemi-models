# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host contracts for UMA ownership, shared packs, and opaque first adjoints."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from nvalchemi_models._kernels.fastf32.linear.route_schedule import (
    _CONSTRUCTION_TOKEN,
    PreparedRouteSchedule,
)
from nvalchemi_models.models.uma._kernels import custom_ops
from nvalchemi_models.models.uma._kernels.conv1 import PreparedUMASConv1
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S


@pytest.mark.parametrize("spec", [UMA_S, UMA_M])
def test_conv1_fake_forward_and_first_adjoint(spec):
    with FakeTensorMode():
        modes = [torch.empty((3, w), requires_grad=True) for w in spec.conv1_input_widths]
        big = torch.empty((spec.conv1_packed_weight_blocks, 128, 128), dtype=torch.bfloat16)
        small = torch.empty((2 * spec.conv1_packed_weight_blocks, 128, 128), dtype=torch.bfloat16)
        out, aux = custom_ops.uma_grouped_conv1(
            *modes,
            big,
            small,
            big,
            small,
            None,
            torch.empty(spec.conv1_raw_output_widths[0]),
            32,
            "balanced",
            2,
            2,
            spec.key,
            spec.conv1_activated_width,
            spec.conv1_auxiliary_width,
            1,
            [],
            [],
        )
        assert out.shape == (3, spec.conv1_activated_width)
        assert aux.shape == (3, spec.conv1_auxiliary_width)
        grads = torch.autograd.grad(out.sum(), modes)
        assert [g.shape for g in grads] == [m.shape for m in modes]


def test_uma_custom_ops_do_not_register_another_grouped_engine():
    assert not hasattr(custom_ops, "bf16x6_grouped_linear")
    assert (
        torch.ops.nvalchemi_models._fastf32_uma_grouped_conv1.default._schema.name
        == "nvalchemi_models::_fastf32_uma_grouped_conv1"
    )


def _conv1_plan(device, routes=2, tile_rows=64):
    return PreparedUMASConv1(
        UMA_S,
        routes,
        32,
        "balanced",
        2,
        2,
        tile_rows,
        SimpleNamespace(device=device, source_guards=(), derived_guards=()),
        torch.empty(0, device=device),
        (),
        SimpleNamespace(forward_calls=0, backward_calls=0),
    )


def test_conv1_route_state_rejects_unowned_raw_tables():
    plan = _conv1_plan(torch.device("cpu"))
    with pytest.raises(TypeError, match="PreparedRouteSchedule"):
        plan._route_state(torch.zeros((1, 4), dtype=torch.int32), rows=5)


def test_conv1_route_state_keeps_builder_table_and_version_sentinel():
    table = torch.zeros((1, 4), dtype=torch.int32)
    sentinel = torch.empty(0, dtype=torch.uint8)
    schedule = PreparedRouteSchedule(
        table,
        sentinel,
        rows=5,
        row_capacity=8,
        route_count=2,
        tile_rows=64,
        token=_CONSTRUCTION_TOKEN,
    )
    plan = _conv1_plan(schedule.device)
    actual, guards, sentinels = plan._route_state(schedule, rows=5)
    assert actual is table
    assert len(guards) == 1 and guards[0] is table
    assert len(sentinels) == 1 and sentinels[0] is sentinel
    with pytest.raises(ValueError, match="row count"):
        plan._route_state(schedule, rows=4)
    table.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        plan._route_state(schedule, rows=5)


@pytest.mark.parametrize("capability", [(8, 0), (9, 0)])
def test_conv1_multiroute_compiles_without_backend_discovery(monkeypatch, capability):
    from nvalchemi_models.models.uma._kernels import _registry

    # Only hardware discovery is simulated; use the real registry and plan.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _index=None: capability)
    device = torch.device("cuda:0")
    backend = _registry.get_backend(device)
    torch._dynamo.reset()
    try:
        with FakeTensorMode():
            table = torch.zeros((2, 4), dtype=torch.int32, device=device)
            sentinel = torch.empty(0, dtype=torch.uint8, device=device)
            schedule = PreparedRouteSchedule(
                table,
                sentinel,
                rows=5,
                row_capacity=8,
                route_count=2,
                tile_rows=backend.conv1_route_tile_rows,
                token=_CONSTRUCTION_TOKEN,
            )
            plan = _conv1_plan(device, tile_rows=backend.conv1_route_tile_rows)

            def call(x):
                result, _, _ = plan._route_state(schedule, rows=x.shape[0])
                return x + 1, result

            output, actual = torch.compile(call, backend="eager", fullgraph=True)(torch.empty(5))
            assert output.shape == (5,)
            assert actual is table
            wrong_tile = PreparedRouteSchedule(
                table,
                sentinel,
                rows=5,
                row_capacity=8,
                route_count=2,
                tile_rows=128 if backend.conv1_route_tile_rows == 64 else 64,
                token=_CONSTRUCTION_TOKEN,
            )
            with pytest.raises(ValueError, match="tile_rows"):
                plan._route_state(wrong_tile, rows=5)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize(
    "module_name,callback",
    [
        ("custom_ops", "_conv1_backward"),
        ("dual_radial_w1", "_dual_radial_w1_backward"),
        ("edge_degree", "_edge_degree_backward"),
    ],
)
def test_custom_op_callbacks_explicitly_reject_higher_order(module_name, callback):
    import importlib

    module = importlib.import_module(f"nvalchemi_models.models.uma._kernels.{module_name}")
    with torch.enable_grad(), pytest.raises(RuntimeError, match="first-derivative-only"):
        if callback in ("_conv1_backward", "_dual_radial_w1_backward"):
            getattr(module, callback)(None, None, None)
        else:
            getattr(module, callback)(None, None)


def test_conv1_reuses_shared_pack_with_explicit_128_path_width(monkeypatch):
    from nvalchemi_models.models.uma._kernels import conv1

    matrices = [torch.zeros(shape) for shape in UMA_S.conv1_gemm_shapes]
    seen = {}

    def pack(blocks, paths, **kwargs):
        seen.update(kwargs)
        assert len(blocks) == len(paths) == UMA_S.conv1_packed_weight_blocks
        raise RuntimeError("shared pack reached")

    monkeypatch.setattr(conv1, "prepare_weight_pack", pack)
    with pytest.raises(RuntimeError, match="shared pack reached"):
        conv1.prepare_uma_conv1(matrices, torch.zeros(640), spec=UMA_S)
    assert seen["path_width"] == 128
    assert seen["guard_sources"] == tuple(matrices)


def test_conv1_proxy_tracing_keeps_opaque_operator_visible():
    from torch.fx.experimental.proxy_tensor import make_fx

    big = torch.empty((60, 128, 128), dtype=torch.bfloat16)
    small = torch.empty((120, 128, 128), dtype=torch.bfloat16)
    weights = SimpleNamespace(
        device=torch.device("cpu"),
        source_guards=(),
        derived_guards=(),
        forward_big=big,
        forward_small=small,
        backward_big=big,
        backward_small=small,
    )
    plan = PreparedUMASConv1(
        UMA_S,
        1,
        32,
        "balanced",
        2,
        2,
        64,
        weights,
        torch.zeros(640),
        (),
        SimpleNamespace(forward_calls=0, backward_calls=0),
    )
    inputs = [torch.empty((3, w)) for w in UMA_S.conv1_input_widths]
    graph = make_fx(lambda *modes: plan(*modes), tracing_mode="fake", _allow_non_fake_inputs=True)(
        *inputs
    )
    assert "nvalchemi_models._fastf32_uma_grouped_conv1" in graph.code


def test_host_imports_do_not_import_device_dsl():
    import os
    import subprocess
    import sys

    script = """
import importlib, sys
names = ('spec', 'dispatch', 'conv1', 'custom_ops', 'dual_radial_w1',
         'edge_degree', 'post_reduce', 'post_reduce_layout', 'radial_wigner',
         'wigner_conv1', 'wigner_conv1_layout')
for name in names:
    importlib.import_module('nvalchemi_models.models.uma._kernels.' + name)
assert not any(n == 'cutlass' or n.startswith('cutlass.') for n in sys.modules)
assert not any(n == 'fairchem' or n.startswith('fairchem.') for n in sys.modules)
"""
    result = subprocess.run(  # noqa: S603 - Trusted static import-isolation test script.
        [sys.executable, "-c", script], env=os.environ, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
