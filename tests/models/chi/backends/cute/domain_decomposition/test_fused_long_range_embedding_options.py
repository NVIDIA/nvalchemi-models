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
"""The domain-decomposed embedding takes the long-range group inside the fused embedding forward (``fused_embedding_long_range_from_list``) when that row accepts the shape, and keeps the unfused list-math shortcut
(logged once) when it refuses; a native CUDA step or a strict run raises the typed refusal instead. Host logic only (the plans are stubbed)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nvalchemi_models.models.chi._backends.cute.domain_decomposition import (
    step as step_module,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import (
    DomainStep,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import (  # noqa: E402
    FUSED_EMBEDDING_LONG_RANGE_FROM_LIST,
)
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    BundleUnsupported,  # noqa: E402
)

ARCHS = (
    "sm_90a",
    "sm_80",
)  # H100 / A100: the architectures whose direct-head periodic boxes hit the fused embedding row's refusal


def _step(arch=None, device="cpu"):
    pipe = SimpleNamespace(spec=None, precision=None, arch=arch, device=device)
    step = SimpleNamespace(
        pipe=pipe, slots_eff=128, route_report=SimpleNamespace(note_by_design=lambda k: None)
    )
    step._long_range_fused_embedding_options = (
        lambda *a, **k: DomainStep._long_range_fused_embedding_options(step, *a, **k)
    )
    return step


def _refuse(*a, **k):
    raise ValueError(
        "fused_embedding_long_range_from_list: the fused embedding forward row cannot serve this call (compiled for G=2, NB=128, HD=512 (got 2, 128, 128))"
    )


def test_long_range_fused_embedding_options_engage(monkeypatch):
    seen = {}
    monkeypatch.setattr(step_module, "embedding_fwd_plan", lambda *a, **k: seen.update(k))
    base = {"fused_embedding": False, "long_range_via_list": True, "list_cutoff": 6.25}
    alt = DomainStep._long_range_fused_embedding_options(_step(), base, 64)
    assert alt == {
        "fused_embedding": True,
        "fused_embedding_long_range_from_list": True,
        "list_cutoff": 6.25,
    }
    assert (
        seen["fused_embedding"] is True
        and seen["fused_embedding_long_range_from_list"] is True
        and "long_range_via_list" not in seen
        and seen["rows"] == 64
        and seen["want_saved"] is False
    )


@pytest.mark.parametrize("arch", ARCHS)
def test_long_range_fused_embedding_refusal_falls_back_or_raises_typed_when_strict(
    monkeypatch, arch
):
    """Strict: the TYPED plan refusal ``BundleUnsupported(code='fused_embedding_long_range_from_list')``, the plan's ValueError as its cause; not strict (a reference pipeline / CPU): ``None``, the unfused shortcut serves."""
    monkeypatch.setattr(step_module, "embedding_fwd_plan", _refuse)
    monkeypatch.setattr(step_module, "_route_strict", lambda *a, **k: False)
    assert (
        DomainStep._long_range_fused_embedding_options(_step(arch), {"fused_embedding": False}, 64)
        is None
    )
    monkeypatch.setattr(step_module, "_route_strict", lambda *a, **k: True)
    with pytest.raises(BundleUnsupported, match="no torch fallback") as ei:
        DomainStep._long_range_fused_embedding_options(_step(arch), {"fused_embedding": False}, 64)
    assert (
        ei.value.code
        == FUSED_EMBEDDING_LONG_RANGE_FROM_LIST
        == "fused_embedding_long_range_from_list"
    )
    assert isinstance(ei.value.__cause__, ValueError)


@pytest.mark.parametrize("arch", ARCHS)
def test_long_range_fused_embedding_refusal_on_a_native_cuda_step_is_typed_even_when_not_strict(
    monkeypatch, arch
):
    """A native CUDA step (arch set, CUDA device) never falls back to the torch shortcut, strict or not; a reference pipeline / CPU keeps it."""
    monkeypatch.setattr(step_module, "embedding_fwd_plan", _refuse)
    monkeypatch.setattr(step_module, "_route_strict", lambda *a, **k: False)
    with pytest.raises(BundleUnsupported, match="no torch fallback") as ei:
        DomainStep._long_range_fused_embedding_options(
            _step(arch, "cuda"), {"fused_embedding": False}, 64
        )
    assert ei.value.code == FUSED_EMBEDDING_LONG_RANGE_FROM_LIST and isinstance(
        ei.value.__cause__, ValueError
    )
    assert (
        DomainStep._long_range_fused_embedding_options(
            _step(None, "cuda"), {"fused_embedding": False}, 64
        )
        is None
    )  # a reference pipeline (arch None)
    assert (
        DomainStep._long_range_fused_embedding_options(
            _step(arch, "cpu"), {"fused_embedding": False}, 64
        )
        is None
    )  # CPU


def test_gradient_forward_options_engage_with_saved_state_and_keep_shortcut_backward(monkeypatch):
    seen = []
    monkeypatch.setattr(step_module, "embedding_fwd_plan", lambda *a, **k: seen.append(k))
    step = _step()
    short = {"fused_embedding": False, "long_range_via_list": True, "list_cutoff": 6.25}
    step._grad_embedding_options = lambda ds: dict(short)
    out = DomainStep._grad_embedding_fwd_options(step, None, 64)
    assert out == {
        "fused_embedding": True,
        "fused_embedding_long_range_from_list": True,
        "list_cutoff": 6.25,
    }
    assert (
        seen[0]["want_saved"] is True
        and seen[0]["fused_embedding_long_range_from_list"] is True
        and "long_range_via_list" not in seen[0]
    )
    assert (
        step._grad_embedding_options(None) == short
    )  # the backward plan's options stay the shortcut's
    DomainStep._grad_embedding_fwd_options(step, None, 64)
    assert len(seen) == 1  # decided once per (rows, width, options)


def test_gradient_forward_options_fall_back_or_raise_when_strict(monkeypatch):
    monkeypatch.setattr(step_module, "embedding_fwd_plan", _refuse)
    step = _step()
    short = {"fused_embedding": False, "long_range_via_list": True}
    step._grad_embedding_options = lambda ds: dict(short)
    monkeypatch.setattr(step_module, "_route_strict", lambda *a, **k: False)
    assert DomainStep._grad_embedding_fwd_options(step, None, 64) == short
    monkeypatch.setattr(step_module, "_route_strict", lambda *a, **k: True)
    with pytest.raises(BundleUnsupported, match="no torch fallback") as ei:
        DomainStep._grad_embedding_fwd_options(step, None, 128)
    assert ei.value.code == FUSED_EMBEDDING_LONG_RANGE_FROM_LIST


def test_gradient_forward_options_untouched_without_a_long_range_group():
    step = _step()
    step._grad_embedding_options = lambda ds: {"list_cutoff": 6.0}
    assert DomainStep._grad_embedding_fwd_options(step, None, 64) == {"list_cutoff": 6.0}
