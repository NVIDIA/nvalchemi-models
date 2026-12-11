# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Native SM90 radial preparation, tails and caller-owned adjoint buffers."""

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear import prepare_dense_linear
from nvalchemi_models.models.uma._backends.fastf32.runtime import _row_scale
from nvalchemi_models.models.uma._kernels import radial_wigner

pytestmark = [pytest.mark.cuda, pytest.mark.exact_capability(9, 0)]


@pytest.fixture(scope="module", autouse=True)
def bounded_reference_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _reference(source, x, wigner, edges, weight, bias):
    """Float64 FC3 and canonical spherical rotation, independent of the schedule."""
    rows = source.shape[0]
    radial = (source @ weight.T + bias).reshape(rows, 12, 128)
    # Node row range and (mode, output row, coefficient start), per radial pair.
    pairs = (
        (0, 1, ((0, 0, 0),)),
        (1, 3, ((0, 1, 4),)),
        (4, 5, ((0, 2, 20),)),
        (1, 3, ((1, 0, 7), (1, 2, 1))),
        (4, 5, ((1, 1, 25), (1, 3, 15))),
        (4, 5, ((2, 0, 30), (2, 1, 10))),
    )
    outputs = [source.new_zeros((rows, width, 2, 128)) for width in (3, 4, 2)]
    for pair, (first, count, terms) in enumerate(pairs):
        for side in (0, 1):
            features = x[edges[side], first : first + count]
            for mode, output_row, start in terms:
                rotated = (wigner[:, start : start + count, None] * features).sum(1)
                outputs[mode][:, output_row, side] = rotated * radial[:, pair * 2 + side]
    return tuple(value.flatten(1) for value in outputs)


@pytest.fixture(scope="module")
def radial_pack():
    generator = torch.Generator(device="cuda").manual_seed(20261206)
    weight = torch.randn(1536, 128, device="cuda", generator=generator) * 0.02
    bias = torch.randn(1536, device="cuda", generator=generator) * 0.01
    grouped = prepare_dense_linear(weight.mT, bias=bias)
    return weight, bias, radial_wigner.PreparedRadialWigner.from_grouped_plan(grouped)


@pytest.mark.parametrize(
    ("rows", "nodes"),
    [
        (0, 3),
        (1, 3),
        (63, 3),
        (64, 3),
        (65, 3),
        (127, 1820),
        (128, 1821),
        (129, 3),
        (257, 2049),
        (257, 6000),
    ],
)
def test_grouped_radial_pack_matches_reference_and_preserves_accumulator(radial_pack, rows, nodes):
    weight, bias, plan = radial_pack
    generator = torch.Generator(device="cuda").manual_seed(9200 + rows)

    def normal(shape):
        return torch.randn(shape, device="cuda", generator=generator) * 0.1

    source = normal((rows, 128)).requires_grad_()
    x = normal((nodes, 9, 128)).requires_grad_()
    wigner = normal((rows, 35)).requires_grad_()
    edge = torch.arange(rows, dtype=torch.int32, device="cuda")
    edges = torch.stack(((edge * 17) % nodes, (edge * 31 + 1) % nodes))
    if rows == 1:
        edges = edges.as_strided((2, 1), (1, 47))
    inputs = (source, x, wigner)
    expected_inputs = tuple(value.detach().cpu().double().requires_grad_() for value in inputs)
    expected = _reference(
        *expected_inputs, edges.cpu().long(), weight.cpu().double(), bias.cpu().double()
    )
    *actual, metadata = plan(source, x, edges, wigner, source_row_scale=_row_scale(source))
    assert not metadata.requires_grad
    incoming = tuple(normal(value.shape) for value in actual)
    gradients = torch.autograd.grad(actual, inputs, incoming)
    expected_gradients = torch.autograd.grad(
        expected, expected_inputs, tuple(value.cpu().double() for value in incoming)
    )
    for result, reference in zip(
        (*actual, *gradients), (*expected, *expected_gradients), strict=True
    ):
        torch.testing.assert_close(result.cpu(), reference.float(), atol=5e-5, rtol=0)

    # Lower-level callers own grad_x initialization: preserve its nonzero seed.
    grad_source = torch.full_like(source, float("nan"))
    grad_wigner = torch.full_like(wigner, float("nan"))
    grad_x = torch.full_like(x, 0.25)
    radial_wigner._radial_wigner_backward_out(
        *incoming,
        source,
        plan.forward_big,
        plan.forward_small,
        plan.bias,
        plan.backward_big,
        plan.backward_small,
        x,
        edges,
        wigner,
        grad_source,
        grad_wigner,
        grad_x,
        plan.guards,
        plan.sentinels,
    )
    for result, reference in zip(
        (grad_source, grad_x, grad_wigner),
        (expected_gradients[0], expected_gradients[1] + 0.25, expected_gradients[2]),
        strict=True,
    ):
        torch.testing.assert_close(result.cpu(), reference.float(), atol=5e-5, rtol=0)


@pytest.mark.parametrize("nodes", [3, 2049])
@pytest.mark.parametrize("emit_row_scale", [False, True])
@pytest.mark.parametrize("scale_source", [False, True])
def test_forward_optional_scale_slots(radial_pack, nodes, emit_row_scale, scale_source):
    from nvalchemi_models.models.uma._kernels.sm90.radial_wigner import runtime

    weight, bias, plan = radial_pack
    rows = 65
    generator = torch.Generator(device="cuda").manual_seed(20261211)
    source = torch.randn(rows, 128, device="cuda", generator=generator) * 0.1
    x = torch.randn(nodes, 9, 128, device="cuda", generator=generator) * 0.1
    wigner = torch.randn(rows, 35, device="cuda", generator=generator) * 0.1
    edge = torch.arange(rows, dtype=torch.int32, device="cuda")
    edges = torch.stack(((edge * 17) % nodes, (edge * 31 + 1) % nodes))
    expected = _reference(
        source.cpu().double(),
        x.cpu().double(),
        wigner.cpu().double(),
        edges.cpu().long(),
        weight.cpu().double(),
        bias.cpu().double(),
    )
    for _ in range(2):
        # Fresh storage also checks that a cached launch uses this call's metadata.
        output_scale = torch.full((rows,), float("nan"), device="cuda") if emit_row_scale else None
        input_scale = _row_scale(source).clone() if scale_source else None
        actual = tuple(torch.empty(rows, width, device="cuda") for width in (768, 1024, 512))
        runtime.run_forward_out(
            source,
            plan.forward_big,
            plan.forward_small,
            plan.bias,
            x,
            edges,
            wigner,
            *actual,
            row_scale=output_scale,
            source_row_scale=input_scale,
        )
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(result.cpu(), reference.float(), atol=5e-5, rtol=0)
        if output_scale is not None:
            assert torch.isfinite(output_scale).all()
            assert (output_scale > 0).all()


@pytest.mark.parametrize("mutated", ["weight", "bias", "packed"])
def test_grouped_radial_source_and_pack_mutations_are_rejected(mutated):
    weight = torch.zeros(1536, 128, device="cuda")
    bias = torch.zeros(1536, device="cuda")
    grouped = prepare_dense_linear(weight.mT, bias=bias)
    plan = radial_wigner.PreparedRadialWigner.from_grouped_plan(grouped)
    {"weight": weight, "bias": bias, "packed": plan.backward_small}[mutated].add_(1)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        plan(
            torch.zeros(1, 128, device="cuda"),
            torch.zeros(1, 9, 128, device="cuda"),
            torch.zeros(2, 1, device="cuda", dtype=torch.int32),
            torch.zeros(1, 35, device="cuda"),
        )


def test_producer_scaled_radial_forward_and_adjoint_cover_large_values():
    weight = torch.eye(128, device="cuda").repeat(12, 1) * 0.125
    bias = torch.full((1536,), 0.25, device="cuda")
    plan = radial_wigner.PreparedRadialWigner.from_fp32_weight(weight, bias)
    source = torch.full((1, 128), 256.0, device="cuda").requires_grad_()
    x = torch.full((1, 9, 128), 16.0, device="cuda").requires_grad_()
    wigner = torch.ones(1, 35, device="cuda").requires_grad_()
    edges = torch.zeros(2, 1, dtype=torch.int32, device="cuda")
    inputs = (source, x, wigner)
    expected_inputs = tuple(value.detach().cpu().double().requires_grad_() for value in inputs)
    *actual, metadata = plan(source, x, edges, wigner, source_row_scale=_row_scale(source))
    assert not metadata.requires_grad
    expected = _reference(
        *expected_inputs, edges.cpu().long(), weight.cpu().double(), bias.cpu().double()
    )
    incoming = tuple(torch.full_like(value, 32.0) for value in actual)
    actual_grad = torch.autograd.grad(actual, inputs, incoming)
    expected_grad = torch.autograd.grad(
        expected, expected_inputs, tuple(value.cpu().double() for value in incoming)
    )
    for result, reference in zip((*actual, *actual_grad), (*expected, *expected_grad), strict=True):
        torch.testing.assert_close(result.cpu(), reference.float(), atol=5e-5, rtol=0)
