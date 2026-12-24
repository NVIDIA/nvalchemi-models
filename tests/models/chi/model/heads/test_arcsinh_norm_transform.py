# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``transform="arcsinh_norm"``: the direct heads' force normalizer acting on the vector LENGTH."""

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._heads.stacked import (
    BatchedDatasetNormalizer,
    magnitude_asinh_compress,
    magnitude_sinh_expand,
)


def _batch():
    # S=2 samples (datasets 0 and 1), one pack of N=5 rows: atoms 0-1 -> sample 0, 2-3 -> sample 1, row 4 padding.
    return SimpleNamespace(
        dataset_id=torch.tensor([0, 1]),
        sample_id=torch.tensor([[0, 0, 1, 1, -1]]),
        atom_mask=torch.tensor([[True, True, True, True, False]]),
        natoms=torch.tensor([2, 2]),
    )


def _normalizer(transform="arcsinh_norm"):
    n = BatchedDatasetNormalizer(
        num_slots=1, num_datasets=2, target_kind="atom", transform=transform
    )
    n.set_slot_stats(0, {0: {"mean": 0.0, "std": 0.5}, 1: {"mean": 0.0, "std": 2.0}})
    return n


def _random_rotation(gen):
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.to(torch.float32)


def test_round_trip_and_direction():
    n = _normalizer()
    b = _batch()
    gen = torch.Generator().manual_seed(0)
    v = torch.randn(1, 1, 5, 3, generator=gen) * torch.tensor([0.01, 0.3, 3.0, 40.0, 1.0]).view(
        1, 1, 5, 1
    )
    p = n.norm(v, b)
    back = n.denorm(p, b)
    assert torch.allclose(back, v, rtol=1e-4, atol=1e-5)
    cos = torch.nn.functional.cosine_similarity(p.flatten(0, 2), v.flatten(0, 2), dim=-1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5)
    # length is asinh(|v|/sigma) with the per-dataset sigma (0.5 for atoms 0-1, 2.0 for atoms 2-3)
    r = v.norm(dim=-1)
    sig = torch.tensor([0.5, 0.5, 2.0, 2.0, 1.0]).view(1, 1, 5)
    assert torch.allclose(p.norm(dim=-1), torch.asinh(r / sig), rtol=1e-5, atol=1e-6)


def test_rotation_equivariant_unlike_per_component_arcsinh():
    b = _batch()
    gen = torch.Generator().manual_seed(1)
    v = torch.randn(1, 1, 5, 3, generator=gen) * 5.0
    rot = _random_rotation(gen)
    n_norm = _normalizer("arcsinh_norm")
    n_comp = _normalizer("arcsinh")
    assert torch.allclose(
        n_norm.norm(v @ rot.T, b), n_norm.norm(v, b) @ rot.T, rtol=1e-4, atol=1e-5
    )
    assert not torch.allclose(
        n_comp.norm(v @ rot.T, b), n_comp.norm(v, b) @ rot.T, rtol=1e-3, atol=1e-3
    )


def test_small_vectors_are_linear_and_zero_is_finite():
    n = _normalizer()
    b = _batch()
    v = torch.tensor(
        [[[[1e-4, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2e-4, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]]
    )
    p = n.norm(v, b)
    assert torch.isfinite(p).all()
    assert torch.allclose(p[0, 0, 0], v[0, 0, 0] / 0.5, rtol=1e-4)
    assert torch.allclose(p[0, 0, 2], v[0, 0, 2] / 2.0, rtol=1e-4)
    assert torch.isfinite(n.denorm(p, b)).all()
    assert torch.equal(n.denorm(torch.zeros_like(v), b), torch.zeros_like(v))


def test_helpers_are_inverse():
    gen = torch.Generator().manual_seed(2)
    v = torch.randn(7, 3, generator=gen, dtype=torch.float64) * 10
    s = torch.rand(7, 1, generator=gen, dtype=torch.float64) + 0.1
    assert torch.allclose(
        magnitude_sinh_expand(magnitude_asinh_compress(v, s), s), v, rtol=1e-10, atol=1e-10
    )


def test_rejects_nonzero_mean_and_energy_kind():
    n = BatchedDatasetNormalizer(
        num_slots=1, num_datasets=1, target_kind="atom", transform="arcsinh_norm"
    )
    with pytest.raises(ValueError, match="no mean"):
        n.set_slot_stats(0, {0: {"mean": 0.1, "std": 1.0}})
    with pytest.raises(ValueError, match="undefined for energies"):
        BatchedDatasetNormalizer(
            num_slots=1, num_datasets=1, target_kind="energy", transform="arcsinh_norm"
        )
    with pytest.raises(ValueError, match="Unknown normalizer transform"):
        BatchedDatasetNormalizer(num_slots=1, num_datasets=1, target_kind="atom", transform="asinh")
