# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The product hook of ``six_term_matmul``: unset, or returning None, the product, its gradients and its double backward are bit-identical
to the product without a hook; a hook that returns a result has its result used."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.linear import six_term_matmul as st


@pytest.fixture(autouse=True)
def _no_hook():
    saved = st.six_term_matmul_fn
    st.six_term_matmul_fn = None
    yield
    st.six_term_matmul_fn = saved


def _run():
    g = torch.Generator().manual_seed(0)
    a = (torch.randn(24, 40, generator=g)).requires_grad_(True)
    b = (torch.randn(40, 16, generator=g)).requires_grad_(True)
    y = st.six_term_matmul(a, b)
    ga, gb = torch.autograd.grad(y.square().sum(), (a, b), create_graph=True)
    gga, ggb = torch.autograd.grad(ga.square().sum() + gb.square().sum(), (a, b))
    return y.detach(), ga.detach(), gb.detach(), gga, ggb


def test_the_hook_is_unset_by_default():
    assert st.six_term_matmul_fn is None


def test_a_hook_returning_none_changes_nothing_bitwise():
    base = _run()
    calls = []
    st.six_term_matmul_fn = lambda a, b: calls.append(1)  # returns None
    again = _run()
    assert calls, "the hook was not consulted"
    for x, y in zip(base, again, strict=True):
        assert torch.equal(x, y)


def test_a_hook_result_is_the_product():
    st.six_term_matmul_fn = lambda a, b: a @ b + 1.0
    a, b = torch.randn(4, 8), torch.randn(8, 3)
    assert torch.equal(st.six_term_matmul(a, b), a @ b + 1.0)


def test_the_slot_product_goes_through_the_hook():
    seen = []
    st.six_term_matmul_fn = lambda a, b: seen.append(tuple(b.shape))
    x, w = torch.randn(5, 8), torch.randn(2, 8, 3)
    st.six_term_slot_matmul(x, w, 1)
    assert seen == [(8, 3)]
