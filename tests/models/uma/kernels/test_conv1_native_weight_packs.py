# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Ownership and compiler contracts for immutable native Conv1 weights."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from nvalchemi_models._kernels.fastf32.linear.plan import _TensorGuard
from nvalchemi_models.models.uma._kernels import custom_ops
from nvalchemi_models.models.uma._kernels.conv1 import PreparedUMASConv1
from nvalchemi_models.models.uma._kernels.spec import UMA_S


def test_conv1_native_packs_survive_fake_forward_and_first_adjoint():
    with FakeTensorMode():
        modes = [torch.empty((3, w), requires_grad=True) for w in UMA_S.conv1_input_widths]
        big = torch.empty((60, 128, 128), dtype=torch.bfloat16)
        small = torch.empty((120, 128, 128), dtype=torch.bfloat16)
        native_forward = torch.empty(3 * big.numel(), dtype=torch.bfloat16)
        out, aux = custom_ops.uma_grouped_conv1(
            *modes,
            big,
            small,
            big,
            small,
            None,
            torch.empty(640),
            32,
            "balanced",
            2,
            2,
            UMA_S.key,
            UMA_S.conv1_activated_width,
            UMA_S.conv1_auxiliary_width,
            1,
            [],
            [],
            native_forward,
            big.clone(),
            small.clone(),
        )
        assert aux.shape == (3, UMA_S.conv1_auxiliary_width)
        grads = torch.autograd.grad(out.sum(), modes)
        assert [g.shape for g in grads] == [m.shape for m in modes]


def test_conv1_checks_native_weight_versions():
    native = torch.zeros(2, dtype=torch.bfloat16)
    weights = SimpleNamespace(check=lambda: None)
    plan = PreparedUMASConv1(
        UMA_S,
        1,
        32,
        "balanced",
        2,
        2,
        64,
        weights,
        torch.empty(0),
        (),
        SimpleNamespace(forward_calls=0, backward_calls=0),
    )
    plan = replace(
        plan,
        _native_forward=native,
        _native_guards=(_TensorGuard.capture("native forward weights", native),),
    )
    plan._check_prepared()
    native.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        plan._check_prepared()


def test_conv1_native_packs_are_registered_and_rebased_on_owner_copy():
    from nvalchemi_models.models.uma._backends.fastf32.ownership import (
        OptimizedOwner,
        RegisteredPlans,
    )

    native = torch.zeros(2, dtype=torch.bfloat16)
    plan = PreparedUMASConv1(
        UMA_S,
        1,
        32,
        "balanced",
        2,
        2,
        64,
        SimpleNamespace(check=lambda: None),
        torch.empty(0),
        (),
        SimpleNamespace(forward_calls=0, backward_calls=0),
        _native_forward=native,
        _native_guards=(_TensorGuard.capture("native forward weights", native),),
    )
    owner = OptimizedOwner()
    owner.runtime = SimpleNamespace(plan=plan)
    owner.plans = RegisteredPlans(owner.runtime, registered=())
    owner._snapshot_state()
    assert any(value is native for value in owner.buffers())
    duplicate = copy.deepcopy(owner)
    copied = duplicate.runtime.plan
    assert copied._native_forward is not native
    assert copied._native_guards[0].source is copied._native_forward
    assert copied.family_operands.native_forward is copied._native_forward
    assert copied.family_operands.native_guards is copied._native_guards
    assert any(value is copied._native_forward for value in duplicate.buffers())
    copied._check_prepared()


@pytest.mark.cuda
@pytest.mark.parametrize("routes", [1, 2])
@pytest.mark.parametrize("rows", [1, 65, 129, 257])
def test_native_packs_match_live_weights_and_support_two_streams(monkeypatch, routes, rows):
    from nvalchemi_models._kernels.fastf32.linear.route_schedule import (
        build_route_row_schedule_device,
    )
    from nvalchemi_models.models.uma._kernels import dispatch
    from nvalchemi_models.models.uma._kernels.conv1 import prepare_uma_conv1

    capability = torch.cuda.get_device_capability()
    if capability == (8, 0):
        from nvalchemi_models.models.uma._kernels.sm80.conv1 import (
            backward_grouped as native_backward,
        )
        from nvalchemi_models.models.uma._kernels.sm80.conv1 import (
            scheduled_forward as native_forward,
        )

        forward_packer = "_weight_packer"
    elif capability == (9, 0):
        from nvalchemi_models.models.uma._kernels.sm90.conv1 import (
            backward as native_backward,
        )
        from nvalchemi_models.models.uma._kernels.sm90.conv1 import (
            forward as native_forward,
        )

        forward_packer = "prepare_forward_weights"
    else:
        pytest.skip("native Conv1 packs require SM80 or SM90")

    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(7124 + routes)

    def random(shape):
        return torch.randn(shape, generator=generator, device=device) * 0.02

    weights = []
    prefix = () if routes == 1 else (routes,)
    for mode, (input_width, output_width) in enumerate(UMA_S.conv1_gemm_shapes):
        if mode == 0:
            matrix = random((*prefix, input_width, output_width))
        else:
            a = random((*prefix, input_width // 2, output_width // 2))
            b = random(a.shape)
            matrix = torch.cat((torch.cat((a, b), -1), torch.cat((-b, a), -1)), -2)
        weights.append(matrix)
    plan = prepare_uma_conv1(weights, random((640,)), spec=UMA_S)
    assert plan._native_forward is not None
    assert plan._native_backward_big is not None
    assert plan._native_backward_small is not None
    sources = [random((rows, width)) for width in UMA_S.conv1_input_widths]
    grad_output = random((rows, UMA_S.conv1_activated_width))
    schedule = None
    if routes > 1:
        schedule = build_route_row_schedule_device(
            torch.tensor([0, rows // 2, rows], device=device),
            torch.tensor([0, 1], device=device),
            rows=rows,
            row_capacity=rows,
            route_count=routes,
            tile_rows=plan.route_tile_rows,
        )
    row_tiles = None if schedule is None else schedule.operands().table

    def live_forward(big, small, native=None):
        return dispatch.run_conv1_forward(
            *sources,
            big,
            small,
            plan._bias,
            spec=UMA_S,
            block_k=32,
            row_tiles=row_tiles,
            route_count=routes,
            native_forward=native,
        )

    expected, auxiliary = live_forward(plan._weights.forward_big, plan._weights.forward_small)
    expected_grad = dispatch.run_conv1_backward(
        grad_output,
        expected,
        auxiliary,
        plan._weights.backward_big,
        plan._weights.backward_small,
        spec=UMA_S,
        block_k=32,
        row_tiles=row_tiles,
        route_count=routes,
    )
    expected_grads = expected_grad.split(tuple(rows * width for width in UMA_S.conv1_input_widths))
    inputs = [[value.clone().requires_grad_() for value in sources] for _ in range(2)]

    # Compile before concurrent launches, then forbid every per-call repacker.
    warm = plan(*inputs[0], schedule)
    torch.autograd.grad(warm, inputs[0], grad_output)

    def unexpected_repack(*args, **kwargs):
        pytest.fail("a frozen Conv1 call attempted to repack its weights")

    streams = [torch.cuda.Stream(device=device) for _ in range(2)]
    producer = torch.cuda.current_stream(device)
    results = []
    with monkeypatch.context() as patch:
        patch.setattr(native_forward, forward_packer, unexpected_repack)
        patch.setattr(native_backward, "prepare_backward_weights", unexpected_repack)
        for stream, values in zip(streams, inputs, strict=True):
            stream.wait_stream(producer)
            with torch.cuda.stream(stream):
                output = plan(*values, schedule)
                gradients = torch.autograd.grad(output, values, grad_output)
                results.append((output, gradients))
        for stream in streams:
            producer.wait_stream(stream)
    for output, gradients in results:
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        for gradient, reference in zip(gradients, expected_grads, strict=True):
            torch.testing.assert_close(gradient.flatten(), reference, atol=0, rtol=0)

    # Low-level callers still own live weights: changing the same tensors must
    # affect the next launch instead of finding a stale identity-based cache.
    big = plan._weights.forward_big.clone()
    small = plan._weights.forward_small.clone()
    first, _ = live_forward(big, small)
    big.zero_()
    small.zero_()
    second, _ = live_forward(big, small)
    fresh_native = native_forward.prepare_forward_weights(big, small)
    reference, _ = live_forward(big, small, fresh_native)
    assert not torch.equal(first, second)
    torch.testing.assert_close(second, reference, atol=0, rtol=0)
