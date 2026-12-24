# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The list attention's first-order backward and the autograd plumbing of its double backward: ``_ListFusedAttentionR7``'s backward is the autograd function ``_ListFusedAttentionR7Bwd``. The kernel side of the double backward is in ``training/test_list_attn_double_backward.py``."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from tests.models.chi._kernel_fixtures import BWD, FWD

P, H, HL, DH, C = 2, 4, 2, 8, 6


class _Recorder:
    """``lfa.kernel(name, dev)`` stand-in: records ``(name, args)`` and writes reproducible random values into the call's
    outputs (the last 4 / 8 arguments of the forward / backward ops)."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def __call__(self, name, device=None):
        rec = self
        n_out = {FWD: 4, BWD: 8}[name]

        class _K:
            def run(self, *args):
                rec.calls.append((name, args))
                g = torch.Generator().manual_seed(100 + len(rec.calls))
                for t in args[-n_out:]:
                    t.copy_(torch.randn(t.shape, generator=g, dtype=torch.float64).to(t.dtype))

        return _K()

    def args(self, name):
        (got,) = (a for n, a in self.calls if n == name)
        return got


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(lfa, "kernel", rec)
    return rec


def _inputs(row0: int, nr: int, n: int, act=torch.bfloat16) -> dict:
    """The function's inputs: ``act`` leaves for q / k / v / gq / gk (bf16 = already the kernels' operands, so
    their saved tensors are the leaves), fp32 geometry; dead slots (dist >= 12), the self image (dist 0) and padding
    atoms so the masks of the second cotangents are exercised."""
    g = torch.Generator().manual_seed(0)

    def r(*s, dt=torch.float32, grad=True):
        return torch.randn(*s, generator=g).to(dt).requires_grad_(grad)

    tr, t = -(-nr // 128), -(-n // 128)
    dist = torch.rand(P, nr, C, generator=g) * 14.0
    dist[:, :, 0] = 0.0
    amask = torch.ones(P, n, dtype=torch.int32)
    amask[:, -5:] = 0
    return {
        "q": r(P, H, nr, DH, dt=act),
        "k": r(P, H, n, DH, dt=act),
        "v": r(P, H, n, DH, dt=act),
        "nbr_disp": r(P, nr, C, 3),
        "nbr_dist": dist,
        "nbr_col": torch.zeros(P, nr, C, dtype=torch.int32),
        "gq": r(P, nr, HL, 64, dt=act),
        "gk": r(P, n, HL, 64, dt=act),
        "pos": r(P, n, 3),
        "amask": amask,
        "sid": torch.where(amask > 0, 0, -1).to(torch.int32),
        "params": r(2, 4),
        "head_mask": torch.ones(P, nr, H),
        "scale": DH**-0.5,
        "list_cutoff": 6.0,
        "dv_cubic_scale": 0.25,
        "tile_rowptr": torch.zeros(P, tr + 1, dtype=torch.int32),
        "tile_cols": torch.full((P, tr * t), -1, dtype=torch.int32),
        "row0": row0,
    }


def _apply(x):
    return lfa._ListFusedAttentionR7.apply(*x.values())


def test_first_order_backward_is_the_backward_call_bitwise(recorder):
    """No create_graph: exactly [fwd, bwd] and the gradients ARE the outputs (fp32 leaves: autograd's cast of
    the bf16 dq / dk / dv; fp32 dgq / dgk / geometry untouched; params = the per-pack sum padded with m's zero)."""
    x = _inputs(0, 256, 256, act=torch.float32)
    o32, D, _ = _apply(x)
    g = torch.Generator().manual_seed(5)
    (
        (o32 * torch.randn(o32.shape, generator=g)).sum()
        + (D * torch.randn(D.shape, generator=g)).sum()
    ).backward()
    assert [c[0] for c in recorder.calls] == [FWD, BWD]
    ba = recorder.args(BWD)
    out = dict(
        zip(["dq", "dk", "dv", "dgq", "dgk", "dparams", "d_nbr_disp", "dpos"], ba[25:], strict=True)
    )
    for key, name in (("q", "dq"), ("k", "dk"), ("v", "dv")):
        assert out[name].dtype == torch.bfloat16 and torch.equal(x[key].grad, out[name].float()), (
            key
        )
    for key, name in (("gq", "dgq"), ("gk", "dgk"), ("nbr_disp", "d_nbr_disp"), ("pos", "dpos")):
        assert torch.equal(x[key].grad, out[name]), key
    assert torch.equal(x["params"].grad, torch.nn.functional.pad(out["dparams"].sum(0), (0, 1)))


def test_first_order_records_no_graph(recorder, monkeypatch):
    """Inside a plain backward the inner function's outputs carry no graph and nothing calls a double-backward kernel."""
    x = _inputs(0, 128, 128)
    seen = {}
    orig = lfa._ListFusedAttentionR7Bwd.apply

    def spy(*a):
        out = orig(*a)
        seen["requires_grad"] = [t.requires_grad for t in out]
        return out

    monkeypatch.setattr(lfa._ListFusedAttentionR7Bwd, "apply", spy)
    o32, _D, _ = _apply(x)
    o32.sum().backward()
    assert seen["requires_grad"] == [False] * 8
    assert [c[0] for c in recorder.calls] == [FWD, BWD]


def test_copied_operands_refuse_a_double_backward(recorder):
    """fp32 operands handed straight to ``.apply`` (no shadows) are copied inside the function: a double backward that
    needs them raises instead of silently dropping their second-order terms."""
    x = _inputs(0, 128, 128, act=torch.float32)
    o32, _D, _ = _apply(x)
    with pytest.raises(NotImplementedError, match="shadows"):
        torch.autograd.grad(o32.sum(), [x["q"]], create_graph=True)
