# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stacked head's six_term GEMMs under ``torch.compile``: every input and weight gets its gradient, equal to the eager step's."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._heads.stacked import _dense_slot_mlp


def _case(device):
    g = torch.Generator().manual_seed(0)
    k, h, i, o, rows = 2, 256, 128, 3, 256
    r = lambda *s: (torch.randn(*s, generator=g) * 0.1).to(device)  # noqa: E731
    x = r(1, rows, h).requires_grad_(True)
    gate, up, down = (
        r(k, h, i).requires_grad_(True),
        r(k, h, i).requires_grad_(True),
        r(k, i, o).requires_grad_(True),
    )
    return x, gate, up, down


def _fn(x, gate, up, down):
    return _dense_slot_mlp(x, gate, up, down, torch.nn.functional.silu)


def _grads(f, case):
    ins = [t.detach().clone().requires_grad_(True) for t in case]
    out = f(*ins)
    (out.square().sum()).backward()
    return out.detach(), [t.grad for t in ins]


_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# no CPU inductor arm: it needs a host compiler the gate nodes do not have; the CPU aot_eager arm covers the autograd wiring
@pytest.mark.parametrize(
    ("device", "backend"),
    [
        ("cpu", "aot_eager"),
        pytest.param("cuda", "aot_eager", marks=_GPU),
        pytest.param("cuda", "inductor", marks=_GPU),
    ],
)
def test_compiled_six_term_head_gradients_equal_eager(device, backend):
    case = _case(device)
    out_e, g_e = _grads(_fn, case)
    out_c, g_c = _grads(torch.compile(_fn, backend=backend), case)
    torch.testing.assert_close(out_c, out_e, rtol=1e-4, atol=1e-5)
    for name, a, b in zip(("x", "gate", "up", "down"), g_c, g_e, strict=True):
        assert a is not None, f"{name}: no gradient under torch.compile({backend})"
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5, msg=lambda m, n=name: f"{n}: {m}")
