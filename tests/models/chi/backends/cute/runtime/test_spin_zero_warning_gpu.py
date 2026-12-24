# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multiplicity 0 through the native model (public ``spin`` 2S = -1, which only a call without ``validate_inputs`` passes): ONE
``SpinZeroWarning`` over many MD-bound calls (the check runs at pack / plan time, not per step), none at 2S = 0 (multiplicity 1)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from tests.models.chi._optimized import optimized

REPO = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    return None if kernel_package()[0] is not None else "release kernel package unavailable"


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")


@pytest.fixture(autouse=True)
def _fresh_spin_registry(monkeypatch):
    """The once-per-scope registry is process-global and keyed by ``id(config)``: a test that ran earlier in the same interpreter (a pytest-xdist worker)
    can have used up the scope's one warning, or leave an address a later model reuses. Each test here starts from an empty registry (restored after)."""
    from nvalchemi_models.models.chi._inputs import packing

    monkeypatch.setattr(packing, "_SPIN_ZERO_WARNED", {})


def _crystal(device="cuda"):
    from tests.models.chi._batches import stack_systems, system_data
    from tests.models.chi._release_fakes import chi_inputs

    a = 5.64
    base = torch.tensor(
        [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=torch.float64
    )
    na_cl = torch.cat([base, base + torch.tensor([0.5, 0.0, 0.0])]) * a
    g = torch.Generator().manual_seed(0)
    pos = (na_cl + 0.03 * torch.randn(na_cl.shape, generator=g, dtype=torch.float64)).float()
    data = system_data(
        positions=pos.to(device), atomic_numbers=torch.tensor([11] * 4 + [17] * 4, device=device),
        cell=(torch.eye(3) * a).unsqueeze(0).to(device), pbc=torch.ones(1, 3, dtype=torch.bool, device=device),
        charge=torch.zeros(1, 1, device=device), spin=torch.ones(1, 1, device=device),
    )  # fmt: skip
    return chi_inputs(stack_systems([data], device=device))


def _model():
    """A random-weight direct model at the shipped embedding dims and a release width, on the kernel path."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = builder_args(
        n_atoms=8, mode="crystal", hidden=768, intermediate=3072, layers=2, num_heads=8
    )
    cfg = {**base_cfg(), **v3_cfg(args), **SHIPPED_EMBED_DIMS, "heads": heads_spec(False)}
    serving = ChiServing(high_precision=True)
    model = ChiModel(ChiSettings(**cfg).construction, serving=serving, device="cuda").eval()
    return optimized(model)[0]


def _spin_warnings_over_calls(twice_spin: int, calls: int = 6) -> int:
    import warnings

    from nvalchemi_models.models.chi._inputs.packing import SpinZeroWarning

    w = _model()
    b = _crystal()
    b["spin"].fill_(twice_spin)
    with warnings.catch_warnings(record=True) as rec, torch.no_grad():
        warnings.simplefilter("always")
        for _ in range(calls):  # pack, capture, replays: the MD hot path
            w(b)
            b["positions"].add_(1e-3)
    return sum(issubclass(r.category, SpinZeroWarning) for r in rec)


def test_spin_zero_warns_once_over_many_calls():
    assert _spin_warnings_over_calls(-1) == 1  # 2S = -1: multiplicity 0


def test_no_spin_warning_at_multiplicity_1():
    assert _spin_warnings_over_calls(0) == 0  # 2S = 0: multiplicity 1
