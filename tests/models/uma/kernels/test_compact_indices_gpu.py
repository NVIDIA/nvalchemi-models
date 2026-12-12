# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""The native compact ABI and checked legacy inputs must launch identical math."""

import pytest
import torch

from nvalchemi_models._kernels.fastf32.linear import prepare_dense_linear
from nvalchemi_models.models.uma._kernels.radial_wigner import PreparedRadialWigner

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize(
    "_capability",
    [
        pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
        pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
    ],
)
def test_radial_wigner_compact_and_legacy_ids_match_across_tails(_capability):
    generator = torch.Generator(device="cuda").manual_seed(20261124)
    weight = torch.randn(128, 1536, device="cuda", generator=generator) * 0.02
    bias = torch.randn(1536, device="cuda", generator=generator) * 0.01
    grouped = prepare_dense_linear(weight, bias=bias)
    plan = PreparedRadialWigner.from_grouped_plan(grouped)
    for rows in (0, 1, 63, 64, 65, 129):
        source = torch.randn(rows, 128, device="cuda", generator=generator) * 0.1
        x = torch.randn(6, 9, 128, device="cuda", generator=generator) * 0.1
        wigner = torch.randn(rows, 35, device="cuda", generator=generator) * 0.1
        edge = torch.arange(rows, device="cuda", dtype=torch.int32)
        base = (edge % 2) * 3
        edges = torch.stack((base + edge % 3, base + (edge + 1) % 3))
        gradients = tuple(
            torch.randn(rows, width, device="cuda", generator=generator) * 0.1
            for width in (768, 1024, 512)
        )
        results = []
        for dtype in (torch.int32, torch.int64):
            inputs = tuple(t.detach().clone().requires_grad_() for t in (source, x, wigner))
            outputs = plan(inputs[0], inputs[1], edges.to(dtype), inputs[2])
            saved_edges = outputs[0].grad_fn.saved_tensors[7]
            assert saved_edges.dtype == torch.int32
            adjoints = torch.autograd.grad(outputs, inputs, gradients)
            results.append((*outputs, *adjoints))
        for compact, legacy in zip(*results, strict=True):
            # Node adjoints use atomics; permit only the existing absolute budget.
            torch.testing.assert_close(compact, legacy, atol=5e-5, rtol=0)
