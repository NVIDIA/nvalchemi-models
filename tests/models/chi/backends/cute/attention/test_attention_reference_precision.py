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

"""The high-precision (six_term) line's attention REFERENCE takes fp32 operands."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO))


BAR = 5e-5  # the precision bar vs fp64 (max normalised error)


@pytest.fixture(autouse=True)
def _shipped_operand_rounding():
    """These tests assert the SHIPPED default (``None``: follow the precision class). The switch is process-global and a file collected or run
    before this one in the same shard (``test_attn_audit`` builds scenes at collection) can leave it forced; conftest puts back what it found, so
    start from the default here (a sharded-run trace: the value was ``False`` at the first test's setup)."""
    ref_mod.set_operand_rounding(None)
    yield


def _inputs(mode: str, seed: int = 0) -> dict:
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    x = _system_inputs(mode, seed=seed)
    return {k: (v.detach() if torch.is_tensor(v) else v) for k, v in x.items()}


def _to32(x: dict) -> dict:
    return {
        k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float64 else v)
        for k, v in x.items()
    }


def _err(a, b) -> float:
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30))


@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_fp32_operand_reference_meets_the_six_term_bar(mode):
    x = _inputs(mode)
    oracle = ref_mod.rect_list_attention_reference(*x.values(), round_bf16=False, delta=0.5)
    x32 = _to32(x)
    exact = ref_mod.rect_list_attention_reference(*x32.values(), round_bf16=False, delta=0.5)
    rounded = ref_mod.rect_list_attention_reference(*x32.values(), round_bf16=True, delta=0.5)
    for name, o, e, r in zip(("o32", "D", "lse"), oracle, exact, rounded, strict=True):
        assert _err(e, o) <= BAR, f"{mode} {name}: fp32-operand reference {_err(e, o):.2e} > {BAR}"
        if (
            name != "lse"
        ):  # the bf16-rounded operands are the x1 class: far outside the bar (the bug this guards)
            assert _err(r, o) > 10 * _err(e, o), (
                f"{mode} {name}: rounding no longer visible ({_err(r, o):.2e})"
            )


def test_default_follows_the_numerics_class():
    """``round_bf16=None`` follows the call site's precision class (``default_round``): bf16 operands on the bf16 line (the default), fp32 on
    the six_term line. ``set_operand_rounding(True / False)`` still forces it; ``None`` returns to the class."""
    assert ref_mod._ROUND_BF16 is None  # the shipped default
    x = _to32(_inputs("crystal"))

    def run(**kw):
        return ref_mod.rect_list_attention_reference(*x.values(), delta=0.5, **kw)

    rounded, exact = run(round_bf16=True), run(round_bf16=False)
    same = lambda a, b: all(torch.equal(u, v) for u, v in zip(a, b, strict=True))  # noqa: E731
    assert ref_mod.operand_rounding(True) is True and same(run(), rounded)
    assert ref_mod.operand_rounding(False) is False and same(run(default_round=False), exact)
    ref_mod.set_operand_rounding(True)  # forced wins over the class
    assert ref_mod.operand_rounding(False) is True and same(run(default_round=False), rounded)
    ref_mod.set_operand_rounding(None)
    assert ref_mod.operand_rounding(False) is False


def test_every_reference_call_site_passes_the_class():
    """High-precision sites: fp32 operands, strong (``round_bf16=False``, wins over a forced setting); bf16-line sites: the class default
    (``default_round=True``), which a forced setting (exact-parity tests) still overrides."""
    import inspect  # noqa: PLC0415

    from nvalchemi_models.models.chi._backends.cute.attention import (
        list_attention as lfa,  # noqa: PLC0415
    )
    from nvalchemi_models.models.chi._backends.cute.attention import stage as att  # noqa: PLC0415

    model_site = inspect.getsource(lfa)
    assert (
        "rnd = False if six_term else None" in model_site
        and "round_bf16=rnd, default_round=True" in model_site
    )
    assert (
        "_dbl_bwd_reference(args, dd, row0, out_dtype=_SIX_TERM_F32, round_bf16=False)"
        in model_site
    )
    release_site = inspect.getsource(att)
    assert release_site.count("round_bf16=False if self.is_high_precision else None") == 2
    assert release_site.count("default_round=None if self.is_high_precision else True") == 2


def test_forced_setting_and_site_default():
    x = _to32(_inputs("crystal"))

    def run(**kw):
        return ref_mod.rect_list_attention_reference(*x.values(), delta=0.5, **kw)

    same = lambda a, b: all(torch.equal(u, v) for u, v in zip(a, b, strict=True))  # noqa: E731
    rounded, exact = run(round_bf16=True), run(round_bf16=False)
    assert same(run(default_round=True), rounded)  # a bf16-line site keeps its class
    ref_mod.set_operand_rounding(False)
    assert same(run(default_round=True), exact)  # a forced setting wins over the site default
    assert same(run(round_bf16=True), rounded)  # ... but not over a strong per-call value
