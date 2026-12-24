# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ChiBackbone.fuse_input_projections`` (inference: [q | rad_q] and [k | v | rad_k] GEMMs) leaves the forward unchanged."""

from __future__ import annotations

import torch

from tests.models.chi.conftest import (
    make_synthetic_packed_batch,
    make_tiny_atomistics,
    make_tiny_stacked_heads,
    set_seed,
)

DATASETS = ("mid", "short", "wide")


def test_fused_projections_match_unfused():
    set_seed(0)
    model = make_tiny_atomistics(
        make_tiny_stacked_heads(dataset_keys=DATASETS),
        disp_rbf_count=8,
        linear_bias_min_value=-23.0,
        learnable_cutoff_init=5.0,
        lattice_max_neighbors=512,
        envelope_cutoff_max=6.0,
        num_attention_heads=4,
        attn_radial_gate=4,
        attn_radial_gate_lmax=1,
        attn_dir_value=True,
        attn_dir_value_lmax=1,
        head_cutoff_caps=[3.0, 6.0],
        head_group_sizes=[2, 2],
        dataset_list=list(DATASETS),
        num_datasets_for_embedding=len(DATASETS),
    ).eval()
    with torch.no_grad():  # the gates start at zero: give them something to do
        for layer in model.model.layers:
            layer.self_attn.rad_q.weight.normal_(std=0.1)
            layer.self_attn.rad_k.weight.normal_(std=0.1)
    batch = make_synthetic_packed_batch(natoms_per_sample=(5, 6, 4), pbc=True)
    batch.dataset_id = torch.tensor([0, 1, 2])
    with torch.no_grad():
        ref = model(batch)
        n = model.model.fuse_input_projections()
        assert n == len(model.model.layers)
        assert (
            model.model.layers[0].self_attn.fused_kv_proj.weight.shape[0]
            > 2 * 4 * model.config.head_dim
        )
        out = model(batch)
    for key in ("energy", "forces"):
        a, b = ref[key][key], out[key][key]
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), (key, float((a - b).abs().max()))
    assert model.model.fuse_input_projections() == len(model.model.layers)  # idempotent


def test_keyside_packed_matches_projections():
    """``keyside_packed`` / ``split_keyside`` (the row-chunked checkpoint's key side as one bf16 buffer of strided views) equal
    the layer's own k-norm / v / rad_k projections, fused or not."""
    set_seed(0)
    model = make_tiny_atomistics(
        make_tiny_stacked_heads(dataset_keys=DATASETS),
        disp_rbf_count=8,
        linear_bias_min_value=-23.0,
        learnable_cutoff_init=5.0,
        lattice_max_neighbors=512,
        envelope_cutoff_max=6.0,
        num_attention_heads=4,
        attn_radial_gate=4,
        attn_radial_gate_lmax=1,
        attn_dir_value=True,
        attn_dir_value_lmax=1,
        head_cutoff_caps=[3.0, 6.0],
        head_group_sizes=[2, 2],
        dataset_list=list(DATASETS),
        num_datasets_for_embedding=len(DATASETS),
    ).eval()
    attn = model.model.layers[0].self_attn
    with torch.no_grad():
        attn.rad_k.weight.normal_(std=0.1)
        x = torch.randn(1, 7, model.config.hidden_size)
        hs = (1, 7, -1, attn.head_dim)
        k_ref = attn.k_norm(attn.k_proj(x).view(hs)).transpose(1, 2).to(torch.bfloat16)
        v_ref = attn.v_proj(x).view(hs).transpose(1, 2).to(torch.bfloat16)
        gk_ref = attn.rad_k(x).view(1, 7, attn.rad_groups, -1).to(torch.bfloat16)
        for fused in (False, True):
            if fused:
                model.model.fuse_input_projections()
            packed = attn.keyside_packed(x)
            assert packed.dtype == torch.bfloat16 and packed.shape == (
                1,
                7,
                2 * 4 * attn.head_dim + gk_ref[0, 0].numel(),
            )
            k, v, gk = attn.split_keyside(packed)
            assert k.shape == k_ref.shape and v.shape == v_ref.shape and gk.shape == gk_ref.shape
            assert (
                k.data_ptr() == packed.data_ptr() and v.stride()[-1] == 1 and gk.stride()[-1] == 1
            )  # views
            for a, b, name in ((k, k_ref, "k"), (v, v_ref, "v"), (gk, gk_ref, "gk")):
                assert torch.allclose(a.float(), b.float(), atol=2e-2, rtol=2e-2), (fused, name)
            k2, v2, gk2 = attn.keyside(x)
            assert torch.equal(k2, k) and torch.equal(v2, v) and torch.equal(gk2, gk)
