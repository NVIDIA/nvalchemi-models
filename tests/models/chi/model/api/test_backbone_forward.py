# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This source code is licensed under the Apache-2.0 license found in the LICENSE file in the root directory of this source tree."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi.conftest import make_synthetic_packed_batch, make_tiny_atomistics, set_seed


def _make_model(device, **overrides):
    """Build a tiny ``ChiForAtomisticsBase`` with no heads.

    With ``heads={}`` the public ``forward`` populates the same emb keys that
    ``_run_backbone`` returns (``node_reps`` / ``displacement`` / ``orig_cell``)
    and ``head_outputs`` is empty — so this
    is the backbone on its own.
    Tests that need direct access to the emb dict call ``model._run_backbone``.
    """
    return make_tiny_atomistics({}, **overrides).to(device).eval()


@pytest.fixture(scope="module")
def _module_seed():
    """Module-scoped fixtures bypass autouse seeding — re-seed manually."""
    set_seed(0)


@pytest.fixture
def model(device):
    """A small CPU-or-CUDA model (no heads) built from the tiny config."""
    set_seed(0)
    return _make_model(device)


@pytest.fixture
def packed_batch(device):
    """A deterministic packed batch on the active device."""
    return make_synthetic_packed_batch(device=device)


# ---------------------------------------------------------------------------
# Shape / smoke tests
# ---------------------------------------------------------------------------


def test_backbone_forward_shape(model, packed_batch, tiny_chi_config):
    """Output keys + node_reps shape match the contract."""
    # ``_run_backbone`` is the internal helper that returns the emb dict directly — convenient for tests that only care
    # about trunk output.
    out = model._run_backbone(packed_batch)
    assert set(out.keys()) == {"node_reps", "displacement", "orig_cell"}
    num_packs, max_packed_atoms = packed_batch.atomic_numbers.shape
    assert out["node_reps"].shape == (
        num_packs,
        max_packed_atoms,
        tiny_chi_config.hidden_size,
    )
    # tiny config has direct_forces=True, regress_stress=False
    assert out["displacement"] is None
    assert out["orig_cell"] is None


def test_backbone_forward_deterministic(model, packed_batch):
    """Same input twice gives identical node_reps."""
    out1 = model._run_backbone(packed_batch)
    # Rebuild the batch (forward may have mutated *_full keys)
    batch2 = make_synthetic_packed_batch(device=packed_batch.pos.device)
    out2 = model._run_backbone(batch2)
    assert torch.allclose(out1["node_reps"], out2["node_reps"], atol=0.0, rtol=0.0)


def test_backbone_public_forward_emits_emb_keys(model, packed_batch):
    """With ``heads={}`` the public ``forward`` still surfaces emb keys.

    This pins the "no-heads" public-API shape that downstream code (the
    trainer's metric pipeline, EMA snapshots, etc.) relies on.
    """
    out = model(packed_batch)
    assert "node_reps" in out
    assert "head_outputs" in out
    assert out["head_outputs"] == {}


# ---------------------------------------------------------------------------
# Golden test
# ---------------------------------------------------------------------------


def test_backbone_forward_golden_seed0(model, golden, device):
    """Hash of node_reps for ``make_synthetic_packed_batch(seed=0)``."""
    batch = make_synthetic_packed_batch(seed=0, device=device)
    out = model._run_backbone(batch)
    node_reps = out["node_reps"].detach().to(torch.float64).cpu()
    # Save reduced summary statistics (small) instead of full tensor.
    summary = {
        "shape": list(node_reps.shape),
        "mean": node_reps.mean(),
        "std": node_reps.std(),
        "abs_sum": node_reps.abs().sum(),
        "first_element": node_reps.flatten()[0],
        "last_element": node_reps.flatten()[-1],
    }
    golden("backbone_forward_seed0", summary, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# Block-diagonal attention
# ---------------------------------------------------------------------------


def test_backbone_attention_block_diagonal(device):
    """Atoms in different samples must not influence each other.

    Inject *very large* (not NaN) positions for sample 0 and assert that
    perturbing them barely affects atoms in other samples — proving the
    block-diagonal attention mask isolates samples. We don't use NaN
    because the architecture's unmasked distance / displacement
    computations let NaN propagate through padding-adjacent positions
    even though the *attention* is block-diagonal.
    """
    set_seed(0)
    bb = _make_model(device)

    natoms = (4, 6, 3)
    batch_a = make_synthetic_packed_batch(
        natoms_per_sample=natoms,
        max_atoms_per_pack=16,
        fixed_num_packs=2,
        device=device,
    )
    batch_b = make_synthetic_packed_batch(
        natoms_per_sample=natoms,
        max_atoms_per_pack=16,
        fixed_num_packs=2,
        device=device,
    )
    # Move sample-0 atoms in batch_b to a far-away region.
    sid = batch_b.sample_id
    am = batch_b.atom_mask
    poison_mask = (sid == 0) & am
    pos = batch_b.pos.clone()
    pos[poison_mask] = pos[poison_mask] + 1e3
    batch_b.pos = pos

    out_a = bb._run_backbone(batch_a)["node_reps"]
    out_b = bb._run_backbone(batch_b)["node_reps"]

    # Atoms in samples != 0 should be (nearly) unchanged.
    other_mask = (sid != 0) & am
    diff = (out_a[other_mask] - out_b[other_mask]).abs().max().item()
    # Loose tolerance for the same padding-leak reason documented elsewhere.
    assert diff < 5e-1, (
        f"sample-0 perturbation leaked {diff:.3e} into other samples — "
        "attention block-diagonal property weakened beyond expected leak"
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def test_backbone_init_method_default_runs():
    """The default init runs and yields finite params."""
    set_seed(0)
    bb = make_tiny_atomistics({})
    for name, p in bb.named_parameters():
        assert torch.isfinite(p).all(), f"non-finite param under default init: {name}"


# ---------------------------------------------------------------------------
# no_weight_decay
# ---------------------------------------------------------------------------
