# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU regression: two DIFFERENT release models in one process do not corrupt each other's captured graphs."""

from __future__ import annotations

import pytest
import torch


def _skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA needed"
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    return None if kernel_package()[0] is not None else "release kernel package unavailable"


def _water_cluster(n_waters: int = 24, seed: int = 0):
    from tests.models.chi._batches import stack_systems, system_data
    from tests.models.chi._release_fakes import chi_inputs

    g = torch.Generator().manual_seed(seed)
    centres = torch.rand(n_waters, 3, generator=g) * 9.0
    pos = []
    for c in centres:
        pos += [c, c + torch.tensor([0.96, 0.0, 0.0]), c + torch.tensor([-0.24, 0.93, 0.0])]
    z = torch.tensor([8, 1, 1] * n_waters)
    n = len(z)
    data = system_data(
        positions=torch.stack(pos).float(),
        atomic_numbers=z,
        cell=torch.zeros(1, 3, 3),
        pbc=torch.zeros(1, 3, dtype=torch.bool),
        charge=torch.zeros(1, 1),
        spin=torch.ones(1, 1),
        energy=torch.zeros(1, 1),
        forces=torch.zeros(n, 3),
    )
    return chi_inputs(stack_systems([data], device="cuda"))


def _model(seed: int):
    """The optimized execution of a random-weight gradient model (seed ``seed``) at the shipped embedding dims and a release width (the
    kernel path; the execution owns its snapshot)."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from tests.models.chi._optimized import optimized
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = builder_args(
        n_atoms=72,
        mode="molecule",
        grad_force=True,
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    cfg = {
        **base_cfg(),
        **v3_cfg(args),
        **SHIPPED_EMBED_DIMS,
        "direct_forces": False,
        "heads": heads_spec(True),
    }
    torch.manual_seed(seed)
    serving = ChiServing(high_precision=True)
    model = ChiModel(ChiSettings(**cfg).construction, serving=serving, device="cuda").eval()
    return optimized(model)[0]


def _call(model, batch):
    out = model(batch)
    return out["energy"].reshape(-1).double().clone(), out["forces"].double().reshape(-1, 3).clone()


@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_a_second_release_model_does_not_corrupt_the_first_ones_graph():
    a, b = _model(0), _model(1)
    batch_a, batch_b = _water_cluster(), _water_cluster()
    for _ in range(4):  # eager, capture at the second call, replays
        ref_a = _call(a, batch_a)
    rep_a = _call(a, batch_a)  # A's own run-to-run floor (fp32 atomics in the backward)
    floor_a, efloor_a = (
        (rep_a[1] - ref_a[1]).abs().max().item(),
        (rep_a[0] - ref_a[0]).abs().max().item(),
    )
    for _ in range(4):  # B's first calls: plan, gather its rows, capture
        ref_b = _call(b, batch_b)
    rep_b = _call(b, batch_b)
    floor_b, efloor_b = (
        (rep_b[1] - ref_b[1]).abs().max().item(),
        (rep_b[0] - ref_b[0]).abs().max().item(),
    )
    # Re-use any block that was freed meanwhile (the allocator hands a freed block to the next same-size request): were A's gathered
    # rows freed by B's first calls, this overwrites them with a poison value before A replays.
    junk = [torch.full((int(512 * 1.6**k),), 123.0, device="cuda") for k in range(22)]
    junk += [
        torch.full((int(512 * 1.6**k),), 123.0, device="cuda", dtype=torch.float64)
        for k in range(20)
    ]
    for _ in range(2):
        e_a, f_a = _call(a, batch_a)  # A replays after B exists
        e_b, f_b = _call(b, batch_b)  # and B replays after A replayed
    # a corrupted replay is off by O(1) eV/A; the same model's own repeat differs by ~1e-5 (not bitwise: atomics)
    tol_a, tol_b = 10 * floor_a + 1e-4, 10 * floor_b + 1e-4
    assert (e_a - ref_a[0]).abs().max().item() <= 10 * efloor_a + 1e-3, (
        "A's energy changed after B's first calls"
    )
    assert (f_a - ref_a[1]).abs().max().item() <= tol_a, (
        "A's replay forces changed after B's first calls"
    )
    assert (e_b - ref_b[0]).abs().max().item() <= 10 * efloor_b + 1e-3, (
        "B's energy changed after A's replay"
    )
    assert (f_b - ref_b[1]).abs().max().item() <= tol_b, (
        "B's replay forces changed after A's replay"
    )
    del junk
