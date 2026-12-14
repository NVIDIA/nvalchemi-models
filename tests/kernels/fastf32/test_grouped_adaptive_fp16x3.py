# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear import (
    build_route_row_schedule_device,
    prepare_dense_linear,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires an SM90 CUDA device",
)
def test_adaptive_grouped_linear_scales_forward_and_input_gradients():
    device = torch.device("cuda")
    factors = torch.tensor([0.125, -0.25], device=device)
    weights = factors[:, None, None] * torch.eye(128, device=device)
    bias = torch.full((128,), 0.5, device=device)
    plan = prepare_dense_linear(
        weights,
        bias=bias,
        arithmetic="fp16x3",
        forward_cta_cap_per_sm=2,
        backward_cta_cap_per_sm=2,
    )
    assert plan.operands().forward_big.dtype == torch.float16

    for row_counts in ((67, 31), (1, 65)):
        first, second = row_counts
        rows = first + second
        schedule = build_route_row_schedule_device(
            torch.tensor([0, first, rows], dtype=torch.int32, device=device),
            torch.tensor([1, 0], dtype=torch.int32, device=device),
            rows=rows,
            row_capacity=rows,
            route_count=2,
        )
        row = torch.arange(rows, device=device)
        magnitude = torch.where(row % 2 == 0, 4096.0, 0.015625)
        x = magnitude[:, None].expand(-1, 128).contiguous().requires_grad_()
        grad = (-2 * magnitude.flip(0))[:, None].expand_as(x).contiguous()
        factor = torch.where(row < first, factors[1], factors[0])[:, None]
        y = plan.bind_route_schedule(schedule)(x)
        (dx,) = torch.autograd.grad(y, x, grad)
        torch.testing.assert_close(y, x.detach() * factor + bias, atol=1e-6, rtol=0)
        torch.testing.assert_close(dx, grad * factor, atol=1e-6, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires an SM90 CUDA device",
)
@pytest.mark.parametrize("complex_input,use_radial", [(False, True), (True, True), (True, False)])
def test_public_grouped_mole_matches_unfused_forward_and_adjoint(complex_input, use_radial):
    from nvalchemi_models.kernels.uma import (
        apply_uma_grouped_mole,
        build_route_row_schedule_device,
        prepare_uma_grouped_mole,
    )

    device = torch.device("cuda")
    width = 128
    counts = (3, 0, 35)
    edges, split = sum(counts), counts[0]
    inner = 2 if complex_input else 1
    generator = torch.Generator(device=device).manual_seed(71)
    # Dyadic coefficients cover large and small magnitudes while allowing an
    # exact FP32 reference, including both real/imaginary dX contributions.
    matrix = torch.eye(width, device=device)
    if complex_input:
        matrix = torch.cat((matrix, -matrix * 0.5), dim=1)
    weights = torch.stack((matrix * 0.125, matrix * -0.25))
    plan = prepare_uma_grouped_mole(weights)
    rows = edges * inner
    schedule = build_route_row_schedule_device(
        torch.tensor([0, split * inner, split * inner, rows], device=device, dtype=torch.int32),
        torch.tensor([1, 1, 0], device=device, dtype=torch.int32),
        rows=rows,
        row_capacity=rows,
        route_count=2,
    )
    bound = plan.bind_route_schedule(schedule)
    x = torch.randint(-64, 65, (edges, inner, width * 2), device=device, generator=generator)[
        ..., ::2
    ].float()
    x = (x * (16 if complex_input else 64)).detach()
    # Exercise both strided copying and radial modulation of strided features.
    x = torch.stack((x, x), dim=-1)[..., 0]
    x = (x if complex_input else x[:, 0]).requires_grad_()
    radial = None
    if use_radial:
        gates = torch.randint(-3, 4, (edges, 2 * width), device=device, generator=generator)
        radial = (gates.to(torch.float32) * 0.0625)[:, ::2].detach().requires_grad_()
    output = apply_uma_grouped_mole(
        bound, x, radial=radial, complex_out_channels=64 if complex_input else None
    )

    factor = torch.ones(edges, device=device)
    factor[:split] = -0.25
    factor[split:] = 0.125
    if complex_input:
        source = x if radial is None else x * radial[:, None]
        first, second = (source * factor[:, None, None]).unbind(1)
        reference = (
            (first + second * 0.5).view(edges, 2, 64),
            (second - first * 0.5).view(edges, 2, 64),
        )
    else:
        source = x if radial is None else x * radial
        reference = ((source * factor[:, None]),)
        output = (output,)
    operands = (x,) if radial is None else (x, radial)
    gradients = tuple(
        (
            torch.randint(-5, 6, (*v.shape, 2), device=device, generator=generator)[..., 0].to(
                torch.float32
            )
            * 0.25
        )
        for v in reference
    )
    for candidate, expected in zip(output, reference, strict=True):
        torch.testing.assert_close(candidate, expected, atol=0, rtol=0)
    for candidate, expected in zip(
        torch.autograd.grad(output, operands, gradients),
        torch.autograd.grad(reference, operands, gradients),
        strict=True,
    ):
        torch.testing.assert_close(candidate, expected, atol=0, rtol=0)
