# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""UMA fusions borrow complete guarded operands through the shared public API."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear import (
    GroupedLinearOperands,
    GroupedLinearPath,
    PreparedGroupedLinear,
)
from nvalchemi_models._kernels.fastf32.linear.plan import _TensorGuard
from nvalchemi_models._kernels.fastf32.linear.route_schedule import (
    _CONSTRUCTION_TOKEN,
    PreparedRouteSchedule,
)
from nvalchemi_models._kernels.fastf32.validation import check_guard_versions


@pytest.mark.parametrize(
    "mutated", ("source", "forward", "backward", "forward_work", "backward_work", "bias")
)
def test_radial_wigner_borrows_consumed_public_operand_guards_and_keeps_cold_check(
    monkeypatch, mutated
):
    from nvalchemi_models.models.uma._kernels import radial_wigner

    tensors = {
        name: torch.zeros(2)
        for name in ("source", "forward", "backward", "forward_work", "backward_work", "bias")
    }
    guards = tuple(_TensorGuard.capture(name, value) for name, value in tensors.items())
    operands = GroupedLinearOperands(
        forward_big=tensors["forward"],
        forward_small=torch.empty(0),
        forward_work=tensors["forward_work"],
        forward_max_contributions=1,
        backward_big=tensors["backward"],
        backward_small=torch.empty(0),
        backward_work=tensors["backward_work"],
        backward_max_contributions=12,
        bias=tensors["bias"],
        guard_tensors=tuple(guard.source for guard in guards),
        guard_sentinels=tuple(guard.version_sentinel for guard in guards),
    )
    checks = []

    def check():
        checks.append(True)
        for guard in guards:
            guard.check()

    # Deliberately expose only public methods: stale private family views must
    # not be needed to create a fused radial/Wigner plan.
    plan = SimpleNamespace(
        route_count=1,
        input_width=128,
        output_width=1536,
        has_bias=True,
        paths=tuple(GroupedLinearPath(0, group * 128) for group in range(12)),
        check=check,
        operands=lambda: operands,
    )
    monkeypatch.setattr(
        radial_wigner,
        "get_backend",
        lambda _device: SimpleNamespace(name="test", radial_wigner_module="test.radial_wigner"),
    )
    fused = radial_wigner.PreparedRadialWigner.from_grouped_plan(plan)
    assert checks == [True]
    retained = [
        index for index, name in enumerate(tensors) if name not in ("forward_work", "backward_work")
    ]
    assert [id(value) for value in fused.guards] == [
        id(operands.guard_tensors[i]) for i in retained
    ]
    assert [id(value) for value in fused.sentinels] == [
        id(operands.guard_sentinels[i]) for i in retained
    ]
    check_guard_versions(fused.guards, fused.sentinels)
    tensors[mutated].add_(1)
    if mutated in ("forward_work", "backward_work"):
        check_guard_versions(fused.guards, fused.sentinels)
    else:
        with pytest.raises(RuntimeError, match="modified after preparation"):
            check_guard_versions(fused.guards, fused.sentinels)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        radial_wigner.PreparedRadialWigner.from_grouped_plan(plan)


def test_conv1_uses_public_route_operands_and_keeps_mutation_checks(monkeypatch):
    from nvalchemi_models.models.uma._kernels.conv1 import PreparedUMASConv1
    from nvalchemi_models.models.uma._kernels.spec import UMA_S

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

    def reject_private(*_args):
        raise AssertionError("UMA must use the shared public route methods")

    monkeypatch.setattr(PreparedRouteSchedule, "_guard_state", reject_private)
    monkeypatch.setattr(PreparedRouteSchedule, "_check_unchanged", reject_private)
    plan = PreparedUMASConv1(
        UMA_S,
        2,
        32,
        "balanced",
        2,
        2,
        64,
        SimpleNamespace(device=table.device, source_guards=(), derived_guards=()),
        torch.empty(0),
        (),
        SimpleNamespace(forward_calls=0, backward_calls=0),
    )
    actual, guards, sentinels = plan.family_route_state(schedule, rows=5)
    assert actual is schedule.operands().table
    assert guards[0] is table and sentinels[0] is sentinel
    with pytest.raises(ValueError, match="row count"):
        plan.family_route_state(schedule, rows=4)
    table.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        plan.family_route_state(schedule, rows=5)


@pytest.mark.parametrize("mutated", ("node_weight", "node_work", "node_bias", "node_table"))
def test_post_reduce_compiled_boundary_carries_node_and_route_guards(monkeypatch, mutated):
    from nvalchemi_models.models.uma._kernels import conv1, post_reduce
    from nvalchemi_models.models.uma._kernels.spec import UMA_S

    device = torch.device("cpu")
    tensors = {name: torch.zeros(2) for name in ("node_weight", "node_work", "node_bias")}
    guards = {name: _TensorGuard.capture(name, value) for name, value in tensors.items()}
    weights = SimpleNamespace(
        device=device,
        forward_big=tensors["node_weight"],
        forward_small=torch.empty(0),
        backward_big=torch.empty(0),
        backward_small=torch.empty(0),
        source_guards=(guards["node_weight"],),
        derived_guards=(),
        check=lambda: guards["node_weight"].check(),
    )
    first = conv1.PreparedUMASConv1(
        UMA_S, 2, 32, "balanced", 2, 2, 64, weights, torch.empty(0), (), SimpleNamespace()
    )
    grouped = PreparedGroupedLinear(
        paths=(GroupedLinearPath(0, 0),),
        route_count=2,
        input_width=UMA_S.post_reduce_logical_paths * UMA_S.hidden_channels,
        output_width=UMA_S.full_rows * UMA_S.sphere_channels,
        path_width=128,
        block_k=32,
        backward_block_k=32,
        scheduler_policy="balanced",
        forward_cta_cap_per_sm=1,
        backward_cta_cap_per_sm=1,
        _weights=weights,
        _forward_work=tensors["node_work"],
        _forward_max_contributions=1,
        _backward_work=torch.empty(0),
        _backward_max_contributions=1,
        _work_guards=(guards["node_work"],),
        _bias=None,
        _bias_guards=(),
        _run_direction=lambda *_args, **_kwargs: pytest.fail("unexpected device launch"),
        _counters=SimpleNamespace(),
    )
    second = post_reduce.PreparedUMASPostReduceConv2(
        UMA_S,
        post_reduce.make_post_reduce_layout(UMA_S),
        grouped,
        tensors["node_bias"],
        (guards["node_bias"],),
    )

    def schedule(rows):
        return PreparedRouteSchedule(
            torch.zeros((1, 4), dtype=torch.int32),
            torch.empty(0, dtype=torch.uint8),
            rows=rows,
            row_capacity=rows,
            route_count=2,
            tile_rows=64,
            token=_CONSTRUCTION_TOKEN,
        )

    edges, nodes = schedule(5), schedule(3)
    tensors["node_table"] = nodes.operands().table
    monkeypatch.setattr(post_reduce, "is_compiler_visible_tracing", lambda: True)

    boundary_signature = inspect.signature(post_reduce._post_reduce_boundary_op._init_fn)

    def boundary(*args):
        # This is the opaque-op entry contract used when Python eager checks
        # are absent: every borrowed tensor keeps its independent sentinel.
        values = boundary_signature.bind(*args).arguments
        guard_tensors = values["guard_tensors"]
        sentinels = values["guard_sentinels"]
        check_guard_versions(guard_tensors, sentinels)
        assert any(value is nodes.operands().table for value in guard_tensors)
        assert all(any(value is tensor for value in guard_tensors) for tensor in tensors.values())
        return torch.empty(3, 9, 128), None, None

    monkeypatch.setattr(post_reduce, "_post_reduce_boundary_op", boundary)
    modes = [torch.empty(5, width) for width in UMA_S.conv1_input_widths]
    rotations, row_ptr = torch.empty(5, 35), torch.zeros(4, dtype=torch.int32)

    def call(node_schedule=nodes):
        return second.run_boundary(
            first, *modes, rotations, row_ptr, edge_tiles=edges, node_tiles=node_schedule
        )

    assert call().shape == (3, 9, 128)
    with pytest.raises(ValueError, match="row count"):
        call(schedule(2))
    with pytest.raises(ValueError, match="row schedule"):
        call(None)
    tensors[mutated].add_(1)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        call()
