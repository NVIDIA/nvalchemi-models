# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Native SM90 Conv1 layouts retain distinct route banks without runtime copies."""

import pytest
import torch

from nvalchemi_models.models.uma._kernels.sm90.conv1 import backward


@pytest.mark.parametrize("routes", [1, 2, 3])
def test_complex_native_views_preserve_each_route_and_alias_storage(routes):
    # The two complex modes own 24 and 6 canonical 128x128 blocks per route,
    # with the leading/residual planes concatenated along each BK32 slab.
    sizes = [routes * blocks * 128 * 128 * 2 for blocks in (24, 6)]
    storage = torch.arange(sum(sizes), dtype=torch.float32)
    views = backward._complex_weight_views(storage, routes)
    for view, chunks, destinations, size, offset in zip(
        views, (8, 4), (4, 2), sizes, (0, sizes[0]), strict=True
    ):
        assert view.shape == (128, 64, 3, chunks, routes * destinations)
        assert view.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
        assert view.numel() == size
        for route in range(routes):
            for destination in range(destinations):
                packed_destination = route * destinations + destination
                expected = offset + packed_destination * chunks * 3 * 128 * 64
                assert view[0, 0, 0, 0, packed_destination].item() == expected
        view[127, 63, 2, chunks - 1, -1] = -123
        assert storage[offset + size - 1].item() == -123


def test_complex_native_views_reject_incomplete_route_bank():
    with pytest.raises(ValueError, match="complex Conv1"):
        backward._complex_weight_views(torch.empty(30 * 128 * 128 * 2), 2)


@pytest.mark.parametrize(
    "options",
    [
        {"block_k": 64, "forward_cta_cap_per_sm": 1, "backward_cta_cap_per_sm": 1},
        {"scheduler_policy": "nvidia"},
        {"forward_cta_cap_per_sm": 1},
        {"backward_cta_cap_per_sm": 1},
    ],
)
def test_sm90_rejects_unsupported_schedule_before_weight_preparation(monkeypatch, options):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from nvalchemi_models.models.uma._kernels import conv1
    from nvalchemi_models.models.uma._kernels.sm90.backend import BACKEND
    from nvalchemi_models.models.uma._kernels.spec import UMA_S

    monkeypatch.setattr(conv1, "get_backend", lambda device: BACKEND)
    monkeypatch.setattr(conv1, "get_backend_name", lambda device: "sm90")

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("invalid schedule reached Gaussian weight preparation")

    monkeypatch.setattr(conv1, "_gaussian_complex_components", unexpected_preparation)
    with FakeTensorMode():
        weights = [torch.empty(shape, device="cuda") for shape in UMA_S.conv1_gemm_shapes]
        bias = torch.empty(640, device="cuda")
        with pytest.raises(ValueError, match="SM90 Conv1 requires"):
            conv1.prepare_uma_conv1(weights, bias, spec=UMA_S, **options)


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("scaled", (False, True))
def test_sm90_forward_and_dx_read_live_nonzero_routes_and_match_strict_fp32(scaled):
    from nvalchemi_models.models.uma._kernels import dispatch
    from nvalchemi_models.models.uma._kernels.conv1 import prepare_uma_conv1
    from nvalchemi_models.models.uma._kernels.spec import UMA_S

    generator = torch.Generator(device="cuda").manual_seed(10483)

    def random(shape):
        return torch.randn(shape, device="cuda", generator=generator) * 0.02

    weights = []
    for mode, (inputs, outputs) in enumerate(UMA_S.conv1_gemm_shapes):
        if mode == 0:
            weights.append(random((3, inputs, outputs)))
        else:
            a = random((3, inputs // 2, outputs // 2))
            b = random(a.shape)
            weights.append(torch.cat((torch.cat((a, b), -1), torch.cat((-b, a), -1)), -2))
    bias = random((640,))
    plan = prepare_uma_conv1(weights, bias, spec=UMA_S)
    assert plan._weights.backward_big.dtype == torch.float16
    from nvalchemi_models.models.uma._backends.fastf32.runtime import _row_scale

    rows = 225
    inputs = [random((rows, width)) for width in UMA_S.conv1_input_widths]
    raw = [random((rows, width)) for width in UMA_S.conv1_raw_output_widths]
    gradients = [torch.empty((rows, width), device="cuda") for width in UMA_S.conv1_input_widths]
    input_scale = _row_scale(torch.cat(inputs, dim=1)) if scaled else None
    gradient_scale = _row_scale(torch.cat(raw, dim=1)) if scaled else None
    segments = [(0, 1), (1, 63), (64, 128), (192, 33)]
    table = torch.zeros((5, 4), device="cuda", dtype=torch.int32)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for routes in ((2, 0, 1, 2), (1, 2, 0, 1)):
            descriptors = [
                [start, length, route, 0]
                for (start, length), route in zip(segments, routes, strict=True)
            ]
            descriptors.append([0, 0, 0, 0])
            # Reuse the same storage and shape: descriptor contents remain live.
            table.copy_(torch.tensor(descriptors, device="cuda", dtype=torch.int32))
            output, auxiliary = dispatch.run_conv1_forward(
                *inputs,
                plan._weights.forward_big,
                plan._weights.forward_small,
                plan._bias,
                spec=UMA_S,
                block_k=32,
                row_tiles=table,
                route_count=3,
                native_forward=plan._native_forward,
                row_scale=input_scale,
            )
            # Canonical full matrices, sigmoid gates and PyTorch SiLU provide
            # an independent reference; no packed/Gaussian kernel math is reused.
            projected = [
                torch.cat(
                    [
                        source[start : start + length] @ weight[route]
                        for (start, length), route in zip(segments, routes, strict=True)
                    ]
                )
                for source, weight in zip(inputs, weights, strict=True)
            ]
            projected[0] = projected[0] + bias
            gates = (
                projected[0][:, : UMA_S.conv1_gate_width].reshape(rows, UMA_S.lmax, 128).sigmoid()
            )
            values = torch.cat((projected[0][:, UMA_S.conv1_gate_width :], *projected[1:]), dim=1)
            values = values.reshape(rows, UMA_S.reduced_rows, 128)
            reference = torch.cat(
                (
                    torch.nn.functional.silu(values[:, 0]),
                    (values[:, 1:] * gates[:, list(UMA_S.conv1_gate_index)]).flatten(1),
                ),
                dim=1,
            )
            with torch.enable_grad():
                scalar = values[:, 0].detach().requires_grad_(True)
                (derivative,) = torch.autograd.grad(
                    torch.nn.functional.silu(scalar), scalar, torch.ones_like(scalar)
                )
            auxiliary_reference = torch.cat((gates.flatten(1), derivative), dim=1)
            torch.testing.assert_close(output, reference, atol=5e-5, rtol=0)
            torch.testing.assert_close(auxiliary, auxiliary_reference, atol=5e-5, rtol=0)
            for gradient in gradients:
                gradient.fill_(float("nan"))
            dispatch.run_conv1_dx_out(
                *raw,
                plan._weights.backward_big,
                plan._weights.backward_small,
                *gradients,
                spec=UMA_S,
                block_k=32,
                row_tiles=table,
                route_count=3,
                native_backward_big=plan._native_backward_big,
                native_backward_small=plan._native_backward_small,
                row_scale=gradient_scale,
            )
            for source, weight, gradient in zip(raw, weights, gradients, strict=True):
                reference = torch.cat(
                    [
                        source[start : start + length] @ weight[route].T
                        for (start, length), route in zip(segments, routes, strict=True)
                    ]
                )
                torch.testing.assert_close(gradient, reference, atol=5e-5, rtol=0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
