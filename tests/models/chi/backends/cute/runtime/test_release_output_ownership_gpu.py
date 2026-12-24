# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native model's output ownership (``ChiModel``, the release packer): by default the energy / forces a call returns are the caller's own and survive the next call of the same composition; ``zero_copy_outputs=True`` returns the persistent buffers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(REPO / "src"), str(REPO)]


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    return None if kernel_package()[0] is not None else "release kernel package unavailable"


pytestmark = pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")


def _crystal(device="cuda"):
    from tests.models.chi._batches import stack_systems, system_data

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
    return stack_systems([data], device=device)


def _model():
    """A random-weight direct model at the shipped embedding dims and a release width (the plain lattice route of a crystal)."""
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
    return ChiModel(ChiSettings(**cfg).construction, serving=serving, device="cuda").eval()


def _two_calls(zero_copy: bool):
    from tests.models.chi._optimized import optimized
    from tests.models.chi._release_fakes import chi_inputs

    w, snap = optimized(
        _model()
    )  # the kernel path: the optimized execution; the snapshot's packer owns the outputs
    snap.zero_copy_outputs = zero_copy
    b = chi_inputs(_crystal())
    with torch.no_grad():
        for _ in range(3):  # pack, capture, replay
            w(b)
        o1 = w(b)
        kept_f, kept_e = o1["forces"].clone(), o1["energy"].clone()
        b["positions"].add_(
            0.05
        )  # the same composition, other positions: the MD binding refills in place
        o2 = w(b)
    return o1, o2, kept_f, kept_e


def test_default_outputs_are_owned_by_the_caller():
    o1, o2, kept_f, kept_e = _two_calls(zero_copy=False)
    assert o1["forces"].data_ptr() != o2["forces"].data_ptr()
    assert torch.equal(o1["forces"], kept_f) and torch.equal(
        o1["energy"], kept_e
    )  # the second call left the first's alone
    assert not torch.equal(
        o2["forces"], kept_f
    )  # negative control: the positions did move the forces


def test_zero_copy_returns_the_persistent_buffers():
    o1, o2, kept_f, _ = _two_calls(zero_copy=True)
    assert (
        o1["forces"].data_ptr() == o2["forces"].data_ptr()
    )  # the same buffer, overwritten by the next call
    assert not torch.equal(o1["forces"], kept_f)
