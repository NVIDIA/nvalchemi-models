# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Layer-0 cutoff groups (``embed_cutoff_caps``): the displacement embedding's head-group twin."""

import math

import pytest
import torch

from tests.models.chi.conftest import (
    make_synthetic_packed_batch,
    make_tiny_atomistics,
    make_tiny_stacked_heads,
    set_seed,
)

CAPS = [3.0, 4.5, 6.0]
needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the image list is a CUDA kernel"
)


DATASETS = ("mid", "short", "wide")  # sorted order = dataset ids 0, 1, 2


def _model(**over):
    # No GQA, the lattice-image list path.
    kw = {
        "disp_rbf_count": 8,
        "linear_bias_min_value": -23.0,
        "learnable_cutoff_init": 5.0,
        "lattice_max_neighbors": 512,
        "envelope_cutoff_max": 6.0,
        "num_attention_heads": 4,
        "dataset_list": list(DATASETS),
        "num_datasets_for_embedding": len(DATASETS),
    }
    kw.update(over)
    return make_tiny_atomistics(make_tiny_stacked_heads(dataset_keys=DATASETS), **kw).cuda()


def _grouped(**over):
    kw = {
        "envelope_cutoff_max": CAPS[0],  # head group 0 is the image-list group: the list's cap
        "head_cutoff_caps": CAPS,
        "head_group_sizes": [2, 1, 1],
        "head_group_datasets": {"short": [0], "mid": [0, 1]},
        "embed_cutoff_caps": CAPS,
    }
    kw.update(over)
    return _model(**kw)


def _batch_with_datasets(ids):
    batch = make_synthetic_packed_batch(natoms_per_sample=(5, 6, 4), pbc=False, device="cuda")
    batch.dataset_id = torch.tensor(ids, dtype=torch.long, device=batch.pos.device)
    return batch


@needs_cuda
def test_structure_and_forward():
    set_seed(0)
    model = _grouped().eval()
    emb = model.model.embed_tokens
    assert emb.disp_envelope is None and emb.embed_group_envelopes.num_groups == 3
    basis = emb.disp_basis
    assert len(basis.rbfs) == 3 and basis.num_basis_total == 24
    # per-group grids span [0, 0.8 * cap]
    for rbf, cap in zip(basis.rbfs, CAPS, strict=True):
        assert math.isclose(float(rbf.centers.max()), 0.8 * cap, rel_tol=1e-6)
    # unseeded groups start min(disp cutoff init, cap - 1 A): never ON the cap (no clamp gradient there)
    assert emb.embed_group_envelopes.cutoff.tolist() == [2.0, 3.5, 5.0]
    assert emb.embed_group_envelopes.cap_margin == 1.0
    # dataset -> group table follows the head-group rule
    table = emb.dataset_embed_group_mask  # rows in sorted(dataset_list) = [mid, short, wide]
    assert table.tolist() == [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
    batch = _batch_with_datasets([1, 2, 0])  # short, wide, mid
    with torch.no_grad():
        out = model(batch)
    assert torch.isfinite(out["energy"]["energy"]).all()
    assert torch.isfinite(out["forces"]["forces"]).all()


@needs_cuda
def test_masked_groups_do_not_reach_restricted_datasets():
    set_seed(0)
    model = _grouped().eval()
    emb = model.model.embed_tokens
    batch = _batch_with_datasets(
        [1, 2, 0]
    )  # sample 0 = short (group 0 only), sample 1 = wide (all)
    data = model.model.embed_tokens  # noqa: F841 (kept for readability of what is perturbed)
    with torch.no_grad():
        ref = model(batch)["forces"]["forces"].clone()
        # Perturb the WIDE groups' envelopes (groups 1 and 2) and their readouts.
        emb.embed_group_envelopes.raw_alpha_cutoff[1:] += 1.0
        emb.embed_group_envelopes.cutoff[1:] -= 0.7
        for lin in list(emb.disp_basis.moment_linears[1:]) + list(emb.disp_basis.occ_linears[1:]):
            lin.weight.add_(0.5)
        new = model(batch)["forces"]["forces"]
    sid = batch.sample_id  # (P, N), -1 padding
    short_atoms = sid == 0
    long_range_atoms = sid == 1
    torch.testing.assert_close(new[short_atoms], ref[short_atoms], rtol=1e-6, atol=1e-6)
    assert not torch.allclose(new[long_range_atoms], ref[long_range_atoms], rtol=1e-3, atol=1e-4)


@needs_cuda
def test_backward_reaches_group_envelopes_and_respects_frozen_rbf():
    """The energy's gradient reaches every group envelope and the moment linears; the RBF centres are buffers, not parameters."""
    set_seed(0)
    model = _grouped().eval()
    batch = _batch_with_datasets([1, 2, 0])
    model(batch)["energy"]["energy"].sum().backward()
    env = model.model.embed_tokens.embed_group_envelopes
    assert env.cutoff.grad is not None and torch.isfinite(env.cutoff.grad).all()
    assert env.raw_alpha_cutoff.grad is not None
    for rbf in model.model.embed_tokens.disp_basis.rbfs:
        assert not isinstance(rbf.centers, torch.nn.Parameter)
    assert all(
        p.grad is not None for p in model.model.embed_tokens.disp_basis.moment_linears.parameters()
    )


@needs_cuda
def test_one_group_equals_single_envelope_model():
    """G=1 with cap = the disp cutoff init and radius scale 1 is the single-envelope model."""
    set_seed(0)
    single = _model(embedding_learnable_cutoff_init=6.0).eval()
    set_seed(0)
    grouped = _model(
        embedding_learnable_cutoff_init=6.0,
        embed_cutoff_caps=[6.0],
        embed_group_rbf_radius_scale=1.0,
    ).eval()
    sd = single.state_dict()
    gd = grouped.state_dict()
    remap = {
        "model.embed_tokens.disp_basis.rbfs.0.centers": "model.embed_tokens.disp_basis.rbf.centers",
        "model.embed_tokens.disp_basis.rbfs.0.log_width": "model.embed_tokens.disp_basis.rbf.log_width",
        "model.embed_tokens.disp_basis.moment_linears.0.weight": "model.embed_tokens.disp_basis.moment_linear.weight",
        "model.embed_tokens.disp_basis.occ_linears.0.weight": "model.embed_tokens.disp_basis.occ_linear.weight",
        "model.embed_tokens.embed_group_envelopes.cutoff": "model.embed_tokens.disp_envelope.cutoff",
        "model.embed_tokens.embed_group_envelopes.raw_alpha_cutoff": "model.embed_tokens.disp_envelope.envelope.raw_alpha_cutoff",
        "model.embed_tokens.embed_group_envelopes.raw_beta_cutoff": "model.embed_tokens.disp_envelope.envelope.raw_beta_cutoff",
        # The group envelopes are shared with the basis module (registered under both names,
        # like the single envelope is under disp_envelope / disp_basis.envelope).
        "model.embed_tokens.disp_basis.group_envelopes.cutoff": "model.embed_tokens.disp_basis.envelope.cutoff",
        "model.embed_tokens.disp_basis.group_envelopes.raw_alpha_cutoff": "model.embed_tokens.disp_basis.envelope.envelope.raw_alpha_cutoff",
        "model.embed_tokens.disp_basis.group_envelopes.raw_beta_cutoff": "model.embed_tokens.disp_basis.envelope.envelope.raw_beta_cutoff",
    }
    new_sd = {}
    for k in gd:
        src = remap.get(k, k)
        assert src in sd, f"{k} has no single-envelope counterpart {src}"
        new_sd[k] = sd[src].reshape(gd[k].shape).clone()
    grouped.load_state_dict(new_sd)
    batch = make_synthetic_packed_batch(natoms_per_sample=(5, 6), pbc=True, device="cuda")
    with torch.no_grad():
        a = single(batch)["forces"]["forces"]
        b = grouped(batch)["forces"]["forces"]
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_config_rejects_bad_group_maps():
    from nvalchemi_models.models.chi._settings import ChiSettings
    from tests.models.chi.conftest import _tiny_chi_config_kwargs

    kw = _tiny_chi_config_kwargs(
        head_cutoff_caps=[6.0, 12.0, 30.0],
        head_group_sizes=[2, 1, 1],
        head_group_datasets={
            "test_ds": [0, 2]
        },  # the embedding groups follow it: group 2 of a 2-group embedding
        embed_cutoff_caps=[3.0, 6.0],
    )
    with pytest.raises(ValueError, match="embed_cutoff_caps has 2 groups"):
        ChiSettings(**kw)
    kw = _tiny_chi_config_kwargs(embed_cutoff_caps=[6.0, 3.0])
    with pytest.raises(ValueError, match="ascending"):
        ChiSettings(**kw)


def test_disp_basis_host_hints_survive_capture(monkeypatch):
    """The group-liveness / cutoff decisions of ``moments_groups`` are remembered from the eager call and reused when
    the stream is capturing (where the device -> host sync is forbidden): the captured path equals the eager one."""
    import torch

    from nvalchemi_models.models.chi._geometry.disp_basis import (
        DispBasisEmbedding,
    )

    class _Emb(DispBasisEmbedding):
        pass

    emb = DispBasisEmbedding.__new__(DispBasisEmbedding)  # only _host_hint is exercised
    torch.nn.Module.__init__(emb)
    calls = []
    gm = torch.ones(2, 3, 2)
    gm[..., 1] = 0

    def compute():
        calls.append(1)
        return gm.reshape(-1, 2).amax(dim=0).tolist()

    assert emb._host_hint("list_live", gm, compute) == [1.0, 0.0] and len(calls) == 1
    # "capturing": the remembered value, no recompute
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert emb._host_hint("list_live", gm, compute) == [1.0, 0.0] and len(calls) == 1
    with pytest.raises(RuntimeError, match="before any eager forward"):
        emb._host_hint("list_cutoffs", gm, compute)
    assert emb._host_hint("x", None, compute) is None
