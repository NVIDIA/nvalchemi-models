# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""fp32 torch mirrors of the CuTe DSL soft-gate helpers pasted into the bundles: the exp2-based tanh / sech^2 / second-derivative expressions, op for op in fp32, against the fp64 closed forms (``gate_clamp.soft_saturate`` / ``soft_saturate_grad`` / ``torch.tanh``)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.attention import gate_clamp as gc

F32 = torch.float32
A, W = 9.0, 1.0  # _GC_A, _GC_W
K = -2.0 * 1.4426950408889634 / W  # _GC_K
ULP10 = torch.finfo(F32).eps * 8.0  # one fp32 ulp at |y| in [8, 16)


def _f(v: float) -> torch.Tensor:
    return torch.tensor(v, dtype=F32)


def _e(x: torch.Tensor) -> torch.Tensor:
    ax = torch.maximum(x, -x)  # cute.arch.fmax(x, -x)
    return torch.exp2((ax - _f(A)) * _f(K))


def dsl_gate_soft(x: torch.Tensor) -> torch.Tensor:
    ax = torch.maximum(x, -x)
    e = _e(x)
    y = _f(A) + _f(W) * ((_f(1.0) - e) / (_f(1.0) + e))
    ys = torch.where(x >= 0, y, -y)
    return torch.where(ax <= A, x, ys)


def dsl_gate_soft_grad(x: torch.Tensor) -> torch.Tensor:
    ax = torch.maximum(x, -x)
    e = _e(x)
    ep = _f(1.0) + e
    g = _f(4.0) * e / (ep * ep)
    return torch.where(ax <= A, torch.ones_like(x), g)


def dsl_gate_soft_grad2(x: torch.Tensor) -> torch.Tensor:
    ax = torch.maximum(x, -x)
    e = _e(x)
    ep = _f(1.0) + e
    g = _f(4.0) * e / (ep * ep)
    t = (_f(1.0) - e) / ep
    h = _f(-2.0 / W) * g * t
    hs = torch.where(x >= 0, h, -h)
    return torch.where(ax <= A, torch.zeros_like(x), hs)


def _grid() -> torch.Tensor:
    g = torch.linspace(-40.0, 40.0, 400_001, dtype=torch.float64)
    edges = torch.tensor(
        [0.0, A, -A, 10.0, -10.0, 1e-30, -1e-30, 1e4, -1e4, 3.0e38, -3.0e38], dtype=torch.float64
    )
    knee = torch.tensor([A, -A], dtype=torch.float64)
    near = torch.cat(
        [knee + d for d in torch.logspace(-7, 0, 200, dtype=torch.float64)]
        + [knee - d for d in torch.logspace(-7, 0, 200, dtype=torch.float64)]
    )
    return torch.cat([g, edges, near]).to(F32)


def test_exp2_tanh_expression_matches_torch_tanh_to_fp32_rounding():
    """(1 - e) / (1 + e) with e = exp2(-2 log2(e) u) is tanh(u) to a few fp32 ulps for every u >= 0 the kernels form."""
    u = torch.cat(
        [torch.linspace(0.0, 30.0, 300_001, dtype=F32), torch.logspace(-8, 0, 2000, dtype=F32)]
    )
    e = torch.exp2(u * _f(-2.0 * 1.4426950408889634))
    th = (_f(1.0) - e) / (_f(1.0) + e)
    ref = torch.tanh(u.double())
    assert torch.isfinite(th).all()
    # absolute: a few ulp(1) (the cancellation in 1 - e near u = 0 costs absolute, not relative, accuracy)
    assert (th.double() - ref).abs().max().item() <= 4 * torch.finfo(F32).eps
    assert torch.equal(
        th[u >= 10.0], torch.ones_like(th[u >= 10.0])
    )  # saturates to exactly 1 (the cap c - 0)


def test_dsl_gate_soft_matches_the_reference():
    x = _grid()
    y = dsl_gate_soft(x)
    ref = gc.soft_saturate(x.double())
    assert torch.isfinite(y).all()
    inside = x.abs() <= A
    assert torch.equal(
        y[inside], x[inside]
    )  # bitwise identity below the knee (the shipped values do not move)
    assert (y.double() - ref).abs().max().item() <= 2 * ULP10
    assert y.abs().max().item() <= gc.CAP  # range (-c, c] in fp32 (rounds to c far out)
    assert torch.equal(torch.sign(y), torch.sign(x))


def test_dsl_gate_soft_grad_matches_the_reference():
    x = _grid()
    g = dsl_gate_soft_grad(x)
    ref = gc.soft_saturate_grad(x.double())
    # 4 e / (1 + e)^2 can round one ulp above 1 just past the knee (e -> 1^-); harmless
    assert torch.isfinite(g).all() and (g >= 0).all() and (g <= 1 + torch.finfo(F32).eps).all()
    assert (g.double() - ref).abs().max().item() <= 4 * torch.finfo(F32).eps
    assert torch.equal(g[x.abs() <= A], torch.ones_like(g[x.abs() <= A]))
    assert dsl_gate_soft_grad(_f(A)).item() == 1.0  # C1 at the knee: e = exp2(0) = 1 -> 4 / 4


def test_dsl_gate_soft_grad2_matches_the_reference():
    x = _grid()
    h = dsl_gate_soft_grad2(x)
    xd = x.double()
    u = (xd.abs() - A) / W
    ref = torch.where(
        xd.abs() <= A,
        torch.zeros_like(xd),
        -2.0 * torch.sign(xd) * (1 - torch.tanh(u) ** 2) * torch.tanh(u) / W,
    )
    assert torch.isfinite(h).all()
    assert (h.double() - ref).abs().max().item() <= 4 * torch.finfo(F32).eps
    # autograd agrees with the closed form (second derivative of the torch reference)
    xs = torch.tensor(
        [-12.0, -9.5, -9.25, 9.125, 9.5, 11.0], dtype=torch.float64, requires_grad=True
    )
    (g1,) = torch.autograd.grad(gc.soft_saturate(xs).sum(), xs, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), xs)
    assert torch.allclose(dsl_gate_soft_grad2(xs.detach().to(F32)).double(), g2, atol=1e-6)


@pytest.mark.parametrize(
    "name", ["list_attention_forward_high_precision", "list_attention_backward_high_precision"]
)
def test_six_term_reach_bundles_implement_soft(name):
    assert name in gc.GATE_BUNDLES
    assert gc.bundle_supports_soft(name)


def dsl_gate_soft_grad_from_weight(ws: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Mirror of the backward bundles' recovery of the soft derivative from the signed stored weight (``cm_satp`` on
    y = ln |w| - x; ws: the signed stored weight, sign = inside the knee; x = m (1 - env))."""
    wa = torch.maximum(ws, -ws)
    y = torch.log2(torch.maximum(wa, _f(1e-37))) * _f(0.6931471805599453) - x
    t = torch.clamp((torch.maximum(y, -y) - _f(A)) * _f(1.0 / W), 0.0, 1.0)
    g = _f(1.0) - t * t
    gw = torch.where(wa > 0, g, torch.zeros_like(g))
    return torch.where(ws > 0, torch.ones_like(g), gw)


@pytest.mark.parametrize("x", [-20.0, -6.0, -1.0, 0.0, 0.5])
def test_dsl_gate_soft_grad_from_weight_recovers_the_derivative(x):
    """The backward's slot workspace keeps only the signed weight w = exp(x + soft(s)) (sign: inside the knee); the
    consumers recover d soft / ds = 1 - ((|ln w - x| - a) / (c - a))^2. In fp32 (exact exp2 / log2 here; the kernel's
    exp2.approx adds ~2 ulp) the recovered factor is within ~1e-5 of sech^2 for the |x + y| the model forms."""
    s = torch.cat(
        [
            torch.linspace(-30.0, 30.0, 120_001, dtype=F32),
            torch.tensor([A, -A, A + 1e-4, -A - 1e-4], dtype=F32),
        ]
    )
    xs = torch.full_like(s, x)
    y = dsl_gate_soft(s)
    w = torch.exp2((xs + y) * _f(1.4426950408889634))
    ws = torch.where((s <= A) & (s >= -A), w, -w)  # the soft producer's flag: inside the KNEE
    d = dsl_gate_soft_grad_from_weight(ws, xs)
    ref = gc.soft_saturate_grad(s.double())
    err = (d.double() - ref).abs()
    assert torch.equal(d[s.abs() <= A], torch.ones_like(d[s.abs() <= A]))
    assert err.max().item() <= 2e-5 * max(1.0, abs(x) / 6.0), err.max().item()
