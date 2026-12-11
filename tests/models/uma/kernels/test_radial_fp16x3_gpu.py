# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Native SM90 radial preparation, tails and caller-owned adjoint buffers."""

import pytest
import torch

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
    return weight, bias, radial_wigner.PreparedRadialWigner.from_fp32_weight(weight, bias)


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
def test_direct_radial_fp16x3_matches_reference_and_preserves_accumulator(radial_pack, rows, nodes):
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
    actual = plan(source, x, edges, wigner)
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


@pytest.mark.parametrize("mutated", ["weight", "bias", "packed"])
def test_direct_radial_cuda_source_and_pack_mutations_are_rejected(mutated):
    weight = torch.zeros(1536, 128, device="cuda")
    bias = torch.zeros(1536, device="cuda")
    plan = radial_wigner.PreparedRadialWigner.from_fp32_weight(weight, bias)
    {"weight": weight, "bias": bias, "packed": plan.backward_small}[mutated].add_(1)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        plan(
            torch.zeros(1, 128, device="cuda"),
            torch.zeros(1, 9, 128, device="cuda"),
            torch.zeros(2, 1, device="cuda", dtype=torch.int32),
            torch.zeros(1, 35, device="cuda"),
        )


@pytest.mark.parametrize(
    ("rows", "nodes", "buckets", "fused_prefix"),
    [(1, 3, 8, True), (1025, 6000, 4, True), (1048577, 2**31 - 1, 8, False)],
)
def test_radial_buckets_stable_permutation_overwrites_every_invocation(
    rows, nodes, buckets, fused_prefix
):
    from cutlass.runtime import make_fake_stream

    from nvalchemi_models.models.uma._kernels.sm90.radial_wigner import split
    from nvalchemi_models.models.uma._kernels.sm90.radial_wigner.runtime import _Runtime

    generator = torch.Generator(device="cuda").manual_seed(3700 + rows)
    edges = torch.randint(nodes, (2, rows), dtype=torch.int32, device="cuda", generator=generator)
    chunks = (rows + split.SPLIT_CHUNK - 1) // split.SPLIT_CHUNK
    counts = torch.full((buckets, chunks), -1, dtype=torch.int32, device="cuda")
    permutation = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
    operation = split.EdgeBuckets(buckets, fused_prefix)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    count = split.cute.compile(
        operation.count,
        _Runtime._dyn(edges, 1),
        _Runtime._dyn(counts, 1, 4),
        split.cutlass.Int32(nodes),
        stream,
        options="--enable-tvm-ffi",
    )
    prefix = None
    if not fused_prefix:
        prefix = split.cute.compile(
            operation.prefix,
            _Runtime._dyn(counts, 1, 4),
            stream,
            options="--enable-tvm-ffi",
        )
    scatter = split.cute.compile(
        operation.scatter,
        _Runtime._dyn(edges, 1),
        _Runtime._dyn(permutation, 0, 4),
        _Runtime._dyn(counts, 1, 4),
        split.cutlass.Int32(nodes),
        stream,
        options="--enable-tvm-ffi",
    )

    # Reuse the compiled functions and workspace with new topology. The second
    # invocation has empty buckets and must not retain any previous histogram.
    for concentrated in (False, True):
        if concentrated:
            edges[0].zero_()
        count(edges, counts, nodes)
        if prefix is not None:
            prefix(counts)
        scatter(edges, permutation, counts, nodes)
        source_buckets = edges[0].long().cpu() * buckets // nodes
        expected = torch.argsort(source_buckets, stable=True)
        torch.testing.assert_close(permutation.cpu().long(), expected, atol=0, rtol=0)
