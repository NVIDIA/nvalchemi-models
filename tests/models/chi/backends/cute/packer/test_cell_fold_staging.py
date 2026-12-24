# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MD cell fold binds the caller's cell tensor once; a call that brings a cell in other storage (a new tensor per call, as a new
mapping per ASE step does) switches ONCE to a buffer the packer owns and copies the caller's cell into it every call, so the bound
plan is never rebound per call and a changed cell value is always the one the kernels read."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._backends.cute.packer import InputPacker


def _c(b=2):
    pbc = torch.ones(b, 3, dtype=torch.bool)
    return {
        "cell_mask": pbc.to(torch.float32).unsqueeze(-1),
        "cell_fill": torch.zeros(b, 3, 3),
        "no_periodic": False,
        "all_periodic": True,
    }


def _cell(scale: float, b=2):
    return torch.eye(3).repeat(b, 1, 1) * 9.0 * scale + 0.1 * torch.arange(
        b * 9, dtype=torch.float32
    ).view(b, 3, 3)


def _fold(md, cell):
    return InputPacker._cell_fold(_c(), md, {"cell": cell}, torch.zeros(3, 3))


def test_the_first_cell_is_bound_in_place_and_a_new_tensor_switches_once():
    md: dict = {}
    first = _cell(1.0)
    f0 = _fold(md, first)
    assert f0["staging"] is False and f0["src_cell"].data_ptr() == first.data_ptr()
    assert _fold(md, first) is f0  # the same tensor: the same fold, nothing copied
    second = _cell(1.01)
    f1 = _fold(md, second)
    assert f1 is not f0 and f1["staging"] is True and f1["src_cell"].data_ptr() != second.data_ptr()
    assert not f1["state"][
        "bound"
    ]  # the one re-bind: the runtime binds the new fold at its next plan
    assert torch.equal(f1["src_cell"].view(2, 3, 3), second)
    buffer = f1["src_cell"]
    for k in range(2, 8):  # a new tensor every call, a new value every call
        cell = _cell(1.0 + 0.01 * k)
        f = _fold(md, cell)
        assert f is f1 and f["src_cell"] is buffer  # the bound object stays: no further re-bind
        assert torch.equal(buffer.view(2, 3, 3), cell)  # and it holds THIS call's cell


def test_the_staging_buffer_is_refilled_when_the_original_tensor_comes_back_changed():
    md: dict = {}
    first = _cell(1.0)
    _fold(md, first)
    f = _fold(md, _cell(1.2))
    assert f["staging"]
    first.mul_(1.05)  # the originally bound tensor, rewritten in place, passed again
    f = _fold(md, first)
    assert torch.equal(f["src_cell"].view(2, 3, 3), first)
