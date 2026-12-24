# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The list-attention reference's CUDA-graph capture form (no host reads: full list capacity, dense heads over every column under the tile CSR's column-tile mask) gives the same outputs and gradients as the eager gathered form (CPU, fp64)."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod


def _run(x, static, monkeypatch, round_bf16):
    monkeypatch.setattr(ref_mod, "_FORCE_STATIC", static)
    x = dict(x)
    disp = x["nbr_disp"].detach().clone().requires_grad_(True)
    q = x["q"].detach().clone().requires_grad_(True)
    x["nbr_disp"], x["q"] = disp, q
    o, D, lse = ref_mod.rect_list_attention_reference(*x.values(), round_bf16=round_bf16, delta=0.5)
    g = torch.Generator().manual_seed(7)
    loss = (o * torch.randn(o.shape, generator=g, dtype=o.dtype)).sum() + (
        D * torch.randn(D.shape, generator=g, dtype=D.dtype)
    ).sum()
    gd, gq = torch.autograd.grad(loss, [disp, q])
    return o.detach(), D.detach(), lse.detach(), gd, gq


@pytest.mark.parametrize("round_bf16", [False, True])
@pytest.mark.parametrize("system", ["crystal", "molecule"])
def test_capture_form_matches_the_gathered_form(monkeypatch, system, round_bf16):
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    x = _system_inputs(system, seed=3)
    eager = _run(x, False, monkeypatch, round_bf16)
    static = _run(x, True, monkeypatch, round_bf16)
    for a, b in zip(eager, static, strict=True):
        assert a.shape == b.shape
        torch.testing.assert_close(b, a, rtol=1e-12, atol=1e-12)


def test_tile_membership_ignores_capacity_padding():
    rowptr = torch.tensor([0, 2, 2, 3])  # 3 row tiles: tile 1 lists nothing
    cols = torch.tensor([0, 2, 1, 7, 7])  # entries past rowptr[-1] = 3 are padding
    m = ref_mod._tile_membership(rowptr, cols, 3, 4)
    assert m.tolist() == [
        [True, False, True, False],
        [False, False, False, False],
        [False, True, False, False],
    ]


def test_reference_traces_fullgraph_under_torch_compile(monkeypatch):
    """The compiled default grad-FT on a GPU whose list attention is this reference traces it (fullgraph): the host-free capture form is
    taken under Dynamo (no ``is_current_stream_capturing`` / .cpu() / .item() in the trace) and matches the eager static form."""
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    x = _system_inputs("crystal", seed=3)
    monkeypatch.setattr(ref_mod, "_FORCE_STATIC", True)
    want = ref_mod.rect_list_attention_reference(*x.values(), delta=0.5)
    monkeypatch.setattr(ref_mod, "_FORCE_STATIC", False)
    torch._dynamo.reset()
    fn = torch.compile(ref_mod.rect_list_attention_reference, backend="eager", fullgraph=True)
    got = fn(*x.values(), delta=0.5)
    for a, b in zip(want, got, strict=True):
        torch.testing.assert_close(b, a, rtol=1e-12, atol=1e-12)


def test_reference_compiles_under_inductor():
    """The traced reference route also LOWERS under Inductor (the compiled default grad-FT): no searchsorted on a sliced boundary view."""
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    x = _system_inputs("crystal", seed=3)
    monkeypatch_static = ref_mod._FORCE_STATIC
    try:
        ref_mod._FORCE_STATIC = True
        want = ref_mod.rect_list_attention_reference(*x.values(), delta=0.5)
    finally:
        ref_mod._FORCE_STATIC = monkeypatch_static
    torch._dynamo.reset()
    # Default Inductor folds the operands' bf16 rounding x.to(bf16).to(f64) away (the joint-graph pointless_convert pattern)
    # and is ~1e-2 off; with these options (each down-cast kept, no joint-graph pattern pass) it is exact
    options = {"emulate_precision_casts": True, "pattern_matcher": False}

    got = torch.compile(ref_mod.rect_list_attention_reference, fullgraph=True, options=options)(
        *x.values(), delta=0.5
    )
    for a, b in zip(want, got, strict=True):
        torch.testing.assert_close(b, a, rtol=1e-9, atol=1e-9)


def test_tile_membership_matches_searchsorted():
    g = torch.Generator().manual_seed(0)
    for _ in range(5):
        t = int(torch.randint(1, 9, (1,), generator=g))
        counts = torch.randint(0, 5, (t,), generator=g)
        rowptr = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
        cap = int(rowptr[-1]) + 3
        j = torch.arange(cap)
        want = torch.searchsorted(rowptr[1:].contiguous(), j, right=True)
        got = (rowptr[1:].unsqueeze(0) <= j.unsqueeze(1)).sum(1)
        assert torch.equal(got, want)
