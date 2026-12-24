# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU cell of the overflow contract: the native model verifies every result (an image-list capacity overflow re-plans, never a wrong
answer)."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi._optimized import optimized

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def _cu() -> dict[str, torch.Tensor]:
    """A rattled 4-atom cubic FCC Cu cell (a = 3.6 A) as the ``make_spec`` mapping."""
    a = 3.6
    basis = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    g = torch.Generator().manual_seed(0)
    pos = basis * a + torch.randn(4, 3, generator=g) * 0.02
    return {
        "atomic_numbers": torch.full((4,), 29, dtype=torch.int32),
        "positions": pos,
        "batch_idx": torch.zeros(4, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 4], dtype=torch.int32),
        "cell": (torch.eye(3) * a).unsqueeze(0),
        "pbc": torch.ones(1, 3, dtype=torch.bool),
        "charge": torch.zeros(1, dtype=torch.int32),
        "spin": torch.zeros(1, dtype=torch.int32),
    }


@pytest.fixture(scope="module")
def network():
    """A random-weight direct model at the shipped embedding dims and a release width (correctness only: the kernel path against the
    reference run on the same weights)."""
    import tests.models.chi._v3_builders as vb
    from tests.models.chi._systems import builder_args

    args = builder_args(
        n_atoms=4,
        mode="crystal",
        grad_force=False,
        dense_heads="auto",
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    args.init_params = True
    torch.manual_seed(0)
    return vb.build_shipped_model(args).eval()


def _native(network):
    from tests.models.chi._release_fakes import _native as native_of

    return native_of(network, device="cuda", high_precision=True)


def test_checked_native_model_matches_the_reference_through_the_overflow(network):
    fast_exec, fast = optimized(
        _native(network)
    )  # the kernel path: the optimized execution and its snapshot
    ref = _native(network)  # the canonical torch reference run
    inp = {k: v.cuda() for k, v in _cu().items()}
    n_replans = 0
    for step in range(
        36
    ):  # the cell shrinks 1.5 % per call: the live image count passes the planned capacity several times
        slots0 = dict(fast.runtime._slots) if fast.runtime is not None else {}
        (e1, f1), (e2, f2) = ((o["energy"], o["forces"]) for o in (fast_exec(inp), ref(inp)))
        assert int(fast.runtime.options.overflow_check_every) == 1
        assert torch.isfinite(f1).all() and torch.isfinite(e1).all(), (
            "the checked path returned a non-finite result"
        )
        tol = 2e-3 * max(1.0, float(f2.abs().max()))
        df = float((f1 - f2).abs().max())
        assert df <= tol, f"checked release vs reference: dF {df:.3e} > {tol:.3e}"
        if step:  # the first call plans the capacity; a later change is a re-plan
            n_replans += int(dict(fast.runtime._slots) != slots0)
        inp = {**inp, "positions": inp["positions"] * 0.985, "cell": inp["cell"] * 0.985}
    assert n_replans >= 1, (
        "the compression never overflowed the planned capacity: the cell is not testing the window"
    )
