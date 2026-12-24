# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm80 default reach BACKWARD kernels read the runtime taper width at ``params[8]``; production hands the untailed ``(2, 4)`` params (8 floats), so without a tail the kernels read whatever sits behind the table."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

ENTRY = KERNELS_ROOT / "sm80/list_attention_backward/entry.py"


@pytest.fixture
def entry(monkeypatch):
    spec = importlib.util.spec_from_file_location("_entry_under_test", ENTRY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: SimpleNamespace(multi_processor_count=108),
    )
    seen = []
    monkeypatch.setattr(
        mod, "_module", lambda *a, **k: SimpleNamespace(run=lambda *args, **kw: seen.append(args))
    )
    mod._CM_TAILS.clear()
    return mod, seen


def _call(mod, params):
    P, H, NR, DH, HL, NB, C = 1, 8, 4, 8, 4, 8, 4
    f = lambda *s: torch.zeros(*s)  # noqa: E731
    return mod.run(
        f(P, H, NR, DH), f(P, H, NR, DH), f(P, H, NR, DH), f(P, NR, C, 3), f(P, NR, C), torch.zeros(P, NR, C, dtype=torch.int32), f(P, NR, HL, NB), f(P, NR, HL, NB), f(P, NR, 3),
        torch.ones(P, NR, dtype=torch.int32), torch.zeros(P, NR, dtype=torch.int32), params, f(P, NR, H), 1.0, 6.0, 1.0 / 36.0, 1, 0, torch.zeros(P, 2, dtype=torch.int32),
        torch.zeros(P, 1, dtype=torch.int32), 0, f(P, NR, H, DH), f(P, H, NR), f(P, NR, H, DH), f(P, NR, HL, 24), f(P, NR, C, 3), f(P, NR, 3),
        f(P, H, NR, DH), f(P, H, NR, DH), f(P, H, NR, DH), f(P, NR, HL, NB), f(P, NR, HL, NB), f(P, 2, 3), f(P, NR, C, 3), f(P, NR, 3),
    )  # fmt: skip


def test_untailed_params_with_a_nan_neighbour_reach_the_kernel_tailed(entry, monkeypatch):
    mod, seen = entry
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.5)
    backing = torch.full(
        (16,), float("nan")
    )  # the table's neighbour is NaN, exactly what an allocator can leave behind it
    backing[:8] = torch.arange(8, dtype=torch.float32)
    _call(mod, backing[:8].view(2, 4))
    got = seen[-1][11]
    assert got.numel() == 16 and torch.equal(got[:8], torch.arange(8, dtype=torch.float32))
    assert (
        got[8].item() == 0.5
        and torch.count_nonzero(got[9:]).item() == 0
        and not torch.isnan(got).any()
    )


def test_tailed_and_untailed_params_are_the_same_call(entry, monkeypatch):
    mod, seen = entry
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.5)
    base = torch.arange(8, dtype=torch.float32)
    tailed = torch.cat([base, torch.tensor([0.5]), torch.zeros(7)])
    _call(mod, base.view(2, 4))
    _call(mod, tailed)
    assert (
        torch.equal(seen[0][11], seen[1][11]) and seen[1][11] is tailed
    )  # a 16-float table is passed through untouched


def test_the_tail_follows_the_process_taper_width(entry, monkeypatch):
    mod, seen = entry
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.25)
    _call(mod, torch.zeros(2, 4))
    assert seen[-1][11][8].item() == 0.25
    monkeypatch.setattr(
        "nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.75
    )  # read on every call (cached per value)
    _call(mod, torch.zeros(2, 4))
    assert seen[-1][11][8].item() == 0.75
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.0)
    with pytest.raises(ValueError, match="attn_cutoff_delta must be"):
        _call(mod, torch.zeros(2, 4))
