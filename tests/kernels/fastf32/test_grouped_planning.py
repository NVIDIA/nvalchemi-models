# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks for grouped FastF32 path expansion and reduction tables."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import torch

import nvalchemi_models._kernels.fastf32.linear.plan as plan_api


def test_public_operands_expose_cached_tensors_and_guard_counters() -> None:
    from nvalchemi_models._kernels.fastf32 import linear

    # Exercise construction and guard behavior without loading the optional
    # CUDA backend; the tensors are real, but no kernel is launched on host.
    weight = torch.tensor([[1.0]], dtype=torch.bfloat16)
    work = torch.tensor([[0, 1, 0, 0]], dtype=torch.int32)
    guard = plan_api._TensorGuard.capture("forward work table", work)
    plan = linear.PreparedGroupedLinear(
        paths=(linear.GroupedLinearPath(0, 0),),
        route_count=1,
        input_width=128,
        output_width=128,
        path_width=128,
        block_k=32,
        backward_block_k=32,
        scheduler_policy=None,
        forward_cta_cap_per_sm=1,
        backward_cta_cap_per_sm=1,
        _weights=plan_api._PreparedWeightPack(weight, weight, weight, weight, 1, (), ()),
        _forward_work=work,
        _forward_max_contributions=1,
        _backward_work=work,
        _backward_max_contributions=1,
        _work_guards=(guard,),
        _bias=None,
        _bias_guards=(),
        _run_direction=lambda *_args, **_kwargs: pytest.fail("unexpected native launch"),
        _counters=plan_api._CallCounters(),
    )
    operands = plan.operands()
    assert isinstance(operands, linear.GroupedLinearOperands)
    assert plan.operands() is operands
    assert operands.forward_big is weight
    assert operands.forward_work is work
    assert operands.guard_tensors[0] is work
    assert operands.guard_sentinels[0] is guard.version_sentinel
    with pytest.raises(FrozenInstanceError):
        operands.forward_max_contributions = 2
    plan.check()
    work.add_(1)
    # Looking up the cached operands does not walk guards. An explicit audit
    # and the launcher's compiled guard both reject the mutation.
    assert plan.operands() is operands
    with pytest.raises(RuntimeError, match="forward work table was modified"):
        plan.check()


def test_overlapping_destinations_build_matched_forward_and_dx_reductions() -> None:
    paths = (
        plan_api.GroupedLinearPath(0, 0),
        plan_api.GroupedLinearPath(128, 0, coefficient=-0.375),
        plan_api.GroupedLinearPath(128, 128, coefficient=0.625),
    )

    forward, forward_max = plan_api._make_work_table(
        paths,
        backward=False,
        destination_width=256,
        device=torch.device("cpu"),
    )
    backward, backward_max = plan_api._make_work_table(
        paths,
        backward=True,
        destination_width=256,
        device=torch.device("cpu"),
    )

    torch.testing.assert_close(
        forward,
        torch.tensor(
            (
                (0, 2, 0, 0, 1, 128),
                (128, 1, 2, 128, -1, 0),
            ),
            dtype=torch.int32,
        ),
    )
    torch.testing.assert_close(
        backward,
        torch.tensor(
            (
                (0, 1, 0, 0, -1, 0),
                (128, 2, 1, 0, 2, 128),
            ),
            dtype=torch.int32,
        ),
    )
    assert forward_max == 2
    assert backward_max == 2


def test_block_diagonal_expansion_keeps_rectangular_blocks_disjoint() -> None:
    first = torch.arange(128 * 256, dtype=torch.float32).reshape(128, 256)
    second = torch.arange(256 * 128, dtype=torch.float32).reshape(256, 128)

    blocks, paths, input_width, output_width = plan_api._expand_block_diagonal_matrices(
        (first, second)
    )

    assert paths == (
        plan_api.GroupedLinearPath(0, 0),
        plan_api.GroupedLinearPath(0, 128),
        plan_api.GroupedLinearPath(128, 256),
        plan_api.GroupedLinearPath(256, 256),
    )
    assert input_width == 384
    assert output_width == 384
    assert len(blocks) == 4
    torch.testing.assert_close(blocks[0], first[:, :128])
    torch.testing.assert_close(blocks[1], first[:, 128:])
    torch.testing.assert_close(blocks[2], second[:128, :])
    torch.testing.assert_close(blocks[3], second[128:, :])


def test_width96_paths_build_exact_forward_and_dx_tables() -> None:
    paths = (
        plan_api.GroupedLinearPath(0, 0, path_width=96),
        plan_api.GroupedLinearPath(96, 0, coefficient=-0.5, path_width=96),
        plan_api.GroupedLinearPath(96, 96, path_width=96),
    )

    specs = plan_api._validate_paths(
        paths,
        group_count=3,
        input_width=192,
        output_width=192,
    )
    forward, forward_max = plan_api._make_work_table(
        specs,
        backward=False,
        destination_width=192,
        device=torch.device("cpu"),
    )
    backward, backward_max = plan_api._make_work_table(
        specs,
        backward=True,
        destination_width=192,
        device=torch.device("cpu"),
    )

    torch.testing.assert_close(
        forward,
        torch.tensor(((0, 2, 0, 0, 1, 96), (96, 1, 2, 96, -1, 0)), dtype=torch.int32),
    )
    torch.testing.assert_close(
        backward,
        torch.tensor(((0, 1, 0, 0, -1, 0), (96, 2, 1, 0, 2, 96)), dtype=torch.int32),
    )
    assert forward_max == backward_max == 2


def test_grouped_paths_reject_mixed_or_unsupported_widths() -> None:
    assert plan_api.GroupedLinearPath(0, 0).path_width == 128

    with pytest.raises(ValueError, match="path_width must be one of"):
        plan_api.GroupedLinearPath(0, 0, path_width=64)

    with pytest.raises(ValueError, match="same path_width"):
        plan_api._validate_paths(
            (
                plan_api.GroupedLinearPath(0, 0),
                plan_api.GroupedLinearPath(0, 0, path_width=96),
            ),
            group_count=2,
            input_width=384,
            output_width=384,
        )


def test_width96_rejects_block_k64_before_device_preparation() -> None:
    weight = torch.empty(96, 96)
    path = plan_api.GroupedLinearPath(0, 0, path_width=96)

    with pytest.raises(ValueError, match="block_k=64 must divide path_width=96"):
        plan_api.prepare_grouped_linear((weight,), (path,), 96, 96, block_k=64)
    with pytest.raises(ValueError, match="backward_block_k=64 must divide path_width=96"):
        plan_api.prepare_grouped_linear(
            (weight,),
            (path,),
            96,
            96,
            block_k=32,
            backward_block_k=64,
        )
