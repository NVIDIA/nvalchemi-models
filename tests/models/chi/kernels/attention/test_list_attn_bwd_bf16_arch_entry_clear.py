# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bf16 list backward's H / A entry (``list_attn_bwd_bf16/kernel/arch_entry.py``) clears the plain 33-argument call's two geometry outputs with ONE CuTe DSL launch (the shared ``nvalchemi_models.models.chi._kernels._flat_clear``), never ``Tensor.zero_``."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

KDIR = KERNELS_ROOT / "common" / "list_attention_backward"


def _entry():
    spec = importlib.util.spec_from_file_location(
        "_test_list_attn_bwd_bf16_arch_entry", KDIR / "entry.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("cc", [8, 9])
def test_plain_call_clears_with_the_cute_launch_not_zero_(monkeypatch, cc):
    ae = _entry()
    seen = {}

    class _Kernel:
        @staticmethod
        def run(*args):
            seen["args"] = args

    class _Clear:
        @staticmethod
        def run(a, b):
            seen["cleared"] = (a, b)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (cc, 0))
    monkeypatch.setattr(ae, "_module", lambda c: _Kernel)
    ae._MOD["clear"] = _Clear
    args = [torch.full((3,), float(i)) for i in range(33)]
    d_nbr_disp, dpos = args[-2], args[-1]

    def no_zero(self):
        raise AssertionError("Tensor.zero_() on the H / A plain backward call")

    monkeypatch.setattr(torch.Tensor, "zero_", no_zero)
    ae.run(*args)
    assert seen["cleared"][0] is d_nbr_disp and seen["cleared"][1] is dpos
    out = seen["args"]
    # the accumulating 35-argument order: the two outputs double as their own accumulators after the 25 head arguments
    assert (
        len(out) == 35
        and out[25] is d_nbr_disp
        and out[26] is dpos
        and out[-2] is d_nbr_disp
        and out[-1] is dpos
    )


def test_accumulating_call_is_not_cleared(monkeypatch):
    ae = _entry()
    called = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    monkeypatch.setattr(
        ae,
        "_module",
        lambda c: type("K", (), {"run": staticmethod(lambda *a: called.append(len(a)))}),
    )
    ae._MOD["clear"] = type(
        "C",
        (),
        {
            "run": staticmethod(
                lambda a, b: pytest.fail("the 35-argument call keeps its accumulators")
            )
        },
    )
    ae.run(*[torch.zeros(1) for _ in range(35)])
    assert called == [35]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("na,nb", [(0, 5), (1, 0), (1000003, 3 * 4096 * 160)])
def test_flat_clear_zeroes_exactly(na, nb):
    pytest.importorskip("cutlass")
    from nvalchemi_models.models.chi._kernels import _flat_clear as fc

    a = torch.full((na + 2,), float("nan"), device="cuda")
    b = torch.full((nb + 2,), 7.0, device="cuda")
    fc.run(a[1 : na + 1], b[1 : nb + 1])
    torch.cuda.synchronize()
    assert torch.equal(a[1 : na + 1], torch.zeros(na, device="cuda")) and torch.equal(
        b[1 : nb + 1], torch.zeros(nb, device="cuda")
    )
    assert (
        torch.isnan(a[0]) and torch.isnan(a[-1]) and b[0] == 7.0 and b[-1] == 7.0
    )  # nothing past the views written
