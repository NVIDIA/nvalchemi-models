# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Native target/gate adjoints across compact-CSR and persistent-pipeline tails."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.uma._kernels.common.post_reduce_backward import (
    run_fused_target_gate_backward,
)
from nvalchemi_models.models.uma._kernels.post_reduce_layout import make_post_reduce_layout
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S


def _inputs(spec, counts, *, offset_csr=False):
    nodes, edges = len(counts), sum(counts)
    generator = torch.Generator(device="cuda").manual_seed(20261205)

    def normal(shape):
        return torch.randn(shape, generator=generator, device="cuda") * 0.1

    row_ptr = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)
    if offset_csr:
        storage = torch.empty(nodes + 2, device="cuda", dtype=torch.int32)
        compact = storage[1:]
        compact.copy_(row_ptr)
        assert compact.data_ptr() % 16 == 4
    else:
        compact = row_ptr.cuda()
    return (
        normal((nodes, spec.post_reduce_logical_paths * spec.hidden_channels)),
        normal((nodes, spec.full_rows, spec.sphere_channels)),
        normal((edges, spec.conv1_activated_width)),
        normal((spec.conv2_output_widths[0],)),
        normal((edges, spec.compact_wigner_width)),
        compact,
        normal((edges, spec.conv1_auxiliary_width)),
    )


def _reference(inputs, spec):
    """Independent float64 adjoint equations using the canonical path mapping."""
    aggregates, grad_node, source, bias, wigner, ptr, auxiliary = (
        value.detach().cpu().to(torch.float64) for value in inputs
    )
    nodes, edges, channels = ptr.numel() - 1, source.shape[0], spec.hidden_channels
    targets = torch.repeat_interleave(torch.arange(nodes), (ptr[1:] - ptr[:-1]).long())
    source = source.view(edges, spec.reduced_rows, channels)
    grad_source = torch.zeros_like(source)
    grad_wigner = torch.zeros_like(wigner)
    bias = bias.view(spec.lmax + 1, channels)
    for degree in make_post_reduce_layout(spec).degrees:
        for mapping in degree.q_mappings:
            for path_index, source_index in enumerate(mapping.source_indices):
                source_row = degree.source_rows[source_index]
                for output_row in range(degree.output_rows):
                    block = (
                        degree.logical_offset
                        + (mapping.contribution_start + path_index) * degree.output_rows
                        + output_row
                    )
                    grad = aggregates[targets, block * channels : (block + 1) * channels]
                    entry = (
                        degree.wigner_offset + output_row * degree.retained_rows + mapping.q_column
                    )
                    grad_source[:, source_row] += wigner[:, entry, None] * grad
                    grad_wigner[:, entry] += (grad * source[:, source_row]).sum(1)
            if mapping.signed_order == 0:
                for output_row in range(degree.output_rows):
                    entry = (
                        degree.wigner_offset + output_row * degree.retained_rows + mapping.q_column
                    )
                    grad_wigner[:, entry] += (
                        grad_node[targets, degree.output_row_offset + output_row]
                        * bias[degree.degree]
                    ).sum(1)
    gates = auxiliary[:, : spec.lmax * channels].view(edges, spec.lmax, channels)
    raw = [
        torch.zeros(edges, width // channels, channels, dtype=torch.float64)
        for width in spec.conv1_raw_output_widths
    ]
    raw[0][:, spec.lmax] = grad_source[:, 0] * auxiliary[:, spec.lmax * channels :]
    for source_row, gate in enumerate(spec.conv1_gate_index, start=1):
        raw[0][:, gate] += grad_source[:, source_row] * source[:, source_row]
        for order in range(spec.mmax + 1):
            begin = spec.m_row_offsets[order]
            if begin <= source_row < begin + spec.m_row_counts[order]:
                row = source_row - begin + (spec.lmax if order == 0 else 0)
                raw[order][:, row] = grad_source[:, source_row] * gates[:, gate]
                break
    for gate in range(spec.lmax):
        raw[0][:, gate] *= 1 - gates[:, gate]
    return tuple(value.flatten(1).float() for value in raw) + (grad_wigner.float(),)


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(UMA_S, marks=pytest.mark.exact_capability(8, 0), id="sm80-small"),
        pytest.param(UMA_M, marks=pytest.mark.exact_capability(8, 0), id="sm80-medium"),
        pytest.param(UMA_S, marks=pytest.mark.exact_capability(9, 0), id="sm90-small"),
    ],
)
@pytest.mark.parametrize("counts", [(), (0, 0, 0), (0, 1, 0), (0, 3, 0, 4, 1, 0)])
def test_native_post_reduce_adjoint_empty_rows_and_four_byte_csr(spec, counts):
    inputs = _inputs(spec, counts, offset_csr=True)
    expected = _reference(inputs, spec)
    actual = run_fused_target_gate_backward(*inputs, spec=spec)
    for output, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(output.cpu(), reference, atol=5e-5, rtol=0)
    # The legacy int64 topology is narrowed by the established checked boundary.
    legacy = (*inputs[:5], inputs[5].to(torch.int64), inputs[6])
    for compact, widened in zip(
        actual, run_fused_target_gate_backward(*legacy, spec=spec), strict=True
    ):
        torch.testing.assert_close(compact, widened, atol=0, rtol=0)


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize(
    "case",
    [
        "one",
        "short",
        "grid-minus",
        "grid-plus",
        "seven-minus",
        "seven-plus",
        "eight",
        "eight-plus",
        "switch-every-edge",
    ],
)
def test_sm90_persistent_post_reduce_pipeline_tails(case):
    cap = 2 * torch.cuda.get_device_properties(0).multi_processor_count
    edges = {
        "one": 1,
        "short": 7,
        "grid-minus": cap - 1,
        "grid-plus": cap + 1,
        "seven-minus": 7 * cap - 1,
        "seven-plus": 7 * cap + 1,
        "eight": 8 * cap,
        "eight-plus": 8 * cap + 1,
        "switch-every-edge": 8 * cap + 3,
    }[case]
    if case == "switch-every-edge":
        counts = (0, *(1 for _ in range(edges)), 0)
    else:
        counts = (0, edges // 3, 0, edges - edges // 3, 0)
    inputs = _inputs(UMA_S, counts)
    expected = _reference(inputs, UMA_S)
    for output, reference in zip(run_fused_target_gate_backward(*inputs), expected, strict=True):
        torch.testing.assert_close(output.cpu(), reference, atol=5e-5, rtol=0)


@pytest.mark.exact_capability(9, 0)
def test_sm90_global_offsets_widen_before_multiplying():
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from nvalchemi_models.models.uma._kernels.sm90.post_reduce_backward_node import _payload_index
    from nvalchemi_models.models.uma._kernels.sm90.post_reduce_backward_persistent import (
        _offset_index,
    )

    widths = (35, 256, 384, 512, 640, 1152, 14208)

    @cute.kernel
    def kernel(rows, offsets):
        lane, _, _ = cute.arch.thread_idx()
        if lane < 4:
            for column in cutlass.range_constexpr(len(widths)):
                offsets[lane, column] = (
                    _payload_index(cutlass.Uint64(rows[lane])) * widths[column] + 17
                )
                offsets[lane + 4, column] = _offset_index(rows[lane], True) * widths[column] + 17

    @cute.jit
    def launch(rows, offsets):
        kernel(rows, offsets).launch(grid=(1, 1, 1), block=(32, 1, 1))

    values = (0, 1, 151147, (1 << 31) - 1)
    rows = torch.tensor(values, device="cuda", dtype=torch.int32)
    offsets = torch.empty((8, len(widths)), device="cuda", dtype=torch.int64)
    args = tuple(from_dlpack(value, assumed_align=16) for value in (rows, offsets))
    cute.compile(launch, *args)(*args)
    expected = torch.tensor([[row * width + 17 for width in widths] for row in values])
    torch.testing.assert_close(offsets.cpu(), expected.repeat(2, 1), atol=0, rtol=0)


@pytest.mark.exact_capability(9, 0)
def test_sm90_node_schedule_with_empty_and_split_target_rows():
    counts = [0, 1, *([33] * 1022)]
    # CTAs split the last stagger targets in descending order. Put the long
    # row midway through that group so both CTAs own a nonempty interval.
    stagger = min(torch.cuda.get_device_properties(0).multi_processor_count, len(counts))
    logical_target = (stagger - 1) // 2
    counts[-1 - logical_target] = 129
    assert 0 < 129 * (logical_target + 1) // stagger < 129
    inputs = _inputs(UMA_S, counts, offset_csr=True)
    expected = _reference(inputs, UMA_S)
    for output, reference in zip(run_fused_target_gate_backward(*inputs), expected, strict=True):
        torch.testing.assert_close(output.cpu(), reference, atol=5e-5, rtol=0)


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("node_owned", [False, True], ids=["persistent", "node"])
def test_sm90_published_row_scale_preserves_adjoint_outputs(node_owned):
    if node_owned:
        counts = [0, 1, *([33] * 1022)]
        stagger = min(torch.cuda.get_device_properties(0).multi_processor_count, len(counts))
        counts[-1 - (stagger - 1) // 2] = 129
    else:
        cap = 2 * torch.cuda.get_device_properties(0).multi_processor_count
        counts = [0, 3, 0, 8 * cap + 1, 0]
    inputs = _inputs(UMA_S, counts, offset_csr=True)
    plain = run_fused_target_gate_backward(*inputs)
    scale = torch.full((sum(counts),), float("nan"), device="cuda", dtype=torch.float32)
    scaled = run_fused_target_gate_backward(*inputs, row_scale=scale)
    for actual, expected in zip(scaled, plain, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    amax = torch.stack([raw.abs().amax(dim=1) for raw in scaled[:3]]).amax(dim=0)
    _, exponent = torch.frexp(amax)
    expected = torch.exp2((14 - exponent).clamp(-100, 100).float())
    expected = torch.where(amax == 0, 256.0, expected)
    torch.testing.assert_close(scale, expected, rtol=0, atol=0)
    assert torch.isfinite(scale).all()
