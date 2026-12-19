# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import builtins

import pytest
import torch

from nvalchemi_models.models.pet._neighbors import prepare_neighbor_data
from nvalchemi_models.models.pet._rotations import (
    _LEBEDEV_ORDERS,
    rotate_neighbors,
    rotational_quadrature,
)


def _random_rotation(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    return q if torch.det(q) > 0 else -q


def _polynomial(points: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Evaluate prod_d (points[d] . directions[d]), a degree-len(directions) polynomial."""
    return torch.prod((points * directions).sum(-1), dim=-1)


def _block_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any SciPy import fail, as on an install without SciPy."""
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name.split(".")[0] == "scipy":
            raise ImportError(f"No module named {name!r}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)


class TestRotationalQuadrature:
    def test_identity_order_needs_no_scipy(self, monkeypatch):
        _block_scipy(monkeypatch)
        rotations, weights = rotational_quadrature(0)
        assert rotations.dtype == weights.dtype == torch.float64
        assert rotations.shape == (2, 3, 3)

    def test_missing_scipy_raises_a_clear_error(self, monkeypatch):
        _block_scipy(monkeypatch)
        with pytest.raises(ImportError, match="SciPy 1.15"):
            rotational_quadrature(3)

    @pytest.mark.parametrize("l_max", [1, 2, 6, 12, 24, 40])
    def test_matches_scipy_quadrature(self, l_max):
        np = pytest.importorskip("numpy")
        scipy_integrate = pytest.importorskip("scipy.integrate")
        transform = pytest.importorskip("scipy.spatial.transform")
        order = min(order for order in _LEBEDEV_ORDERS if order >= l_max)
        nodes, node_weights = scipy_integrate.lebedev_rule(order)
        num_inplane = 2 * l_max + 1
        alpha = np.arctan2(nodes[1], nodes[0])
        beta = np.arccos(np.clip(nodes[2], -1.0, 1.0))
        gamma = np.linspace(0.0, 2.0 * np.pi, num_inplane, endpoint=False)
        euler = np.stack(
            (
                np.repeat(alpha, num_inplane),
                np.repeat(beta, num_inplane),
                np.tile(gamma, alpha.size),
            ),
            axis=-1,
        )
        proper = torch.from_numpy(transform.Rotation.from_euler("ZYZ", euler).as_matrix())
        expected_weights = torch.from_numpy(
            np.repeat(node_weights / (4.0 * np.pi * num_inplane), num_inplane)
        )
        rotations, weights = rotational_quadrature(l_max)
        torch.testing.assert_close(rotations, torch.cat((proper, -proper)), rtol=0, atol=2e-15)
        torch.testing.assert_close(
            weights, torch.cat((expected_weights, expected_weights)) / 2, rtol=0, atol=0
        )

    @pytest.mark.parametrize("l_max", [0, 1, 3, 6])
    def test_orthogonal_weights_sum_to_one_and_include_inversion(self, l_max):
        rotations, weights = rotational_quadrature(l_max)
        identity = torch.eye(3, dtype=torch.float64).expand_as(rotations)
        torch.testing.assert_close(rotations @ rotations.transpose(-1, -2), identity)
        assert bool((weights > 0).all())
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0, dtype=torch.float64))
        determinants = torch.det(rotations)
        half = rotations.shape[0] // 2
        torch.testing.assert_close(determinants[:half], torch.ones(half, dtype=torch.float64))
        torch.testing.assert_close(determinants[half:], -torch.ones(half, dtype=torch.float64))

    @pytest.mark.parametrize("l_max", [2, 4, 5])
    def test_average_is_invariant_up_to_l_max(self, l_max):
        # A polynomial of degree <= l_max only has angular components up to
        # l_max, so its quadrature average must not depend on orientation.
        rotations, weights = rotational_quadrature(l_max)
        generator = torch.Generator().manual_seed(l_max)
        points = torch.randn(l_max, 3, generator=generator, dtype=torch.float64)
        directions = torch.randn(l_max, 3, generator=generator, dtype=torch.float64)

        def averaged(x: torch.Tensor) -> torch.Tensor:
            rotated = torch.einsum("rab,pb->rpa", rotations, x)
            return weights @ _polynomial(rotated, directions)

        reference = averaged(points)
        for seed in range(3):
            turned = points @ _random_rotation(seed).T
            torch.testing.assert_close(averaged(turned), reference)
            torch.testing.assert_close(averaged(-turned), reference)

    def test_odd_degree_averages_to_zero(self):
        # Inversion flips every odd-degree polynomial, so it averages out.
        rotations, weights = rotational_quadrature(3)
        points = torch.randn(3, 3, dtype=torch.float64)
        directions = torch.randn(3, 3, dtype=torch.float64)
        rotated = torch.einsum("rab,pb->rpa", rotations, points)
        average = weights @ _polynomial(rotated, directions)
        torch.testing.assert_close(average, torch.tensor(0.0, dtype=torch.float64))

    def test_rejects_out_of_range_order(self):
        with pytest.raises(ValueError):
            rotational_quadrature(-1)
        with pytest.raises(ValueError):
            rotational_quadrature(132)


class TestRotateNeighbors:
    def test_rotates_vectors_and_keeps_copies_independent(self):
        species = torch.tensor([0, 1, 1], dtype=torch.int32)
        neighbor_matrix = torch.tensor([[1, 2, 0], [0, 2, 0], [0, 1, 0]], dtype=torch.int32)
        num_neighbors = torch.tensor([2, 2, 2], dtype=torch.int32)
        positions = torch.tensor([[0.0, 0.0, 0.1], [0.0, 0.8, -0.5], [0.0, -0.8, -0.5]])
        vectors = positions[neighbor_matrix.long()] - positions[:, None, :]
        vectors = torch.where((torch.arange(3) < 2)[None, :, None], vectors, 0.0)
        prepared = prepare_neighbor_data(
            species,
            neighbor_matrix,
            num_neighbors,
            vectors,
            None,
            cutoff=3.0,
            cutoff_width=0.5,
            cutoff_function="bump",
        )
        rotations = rotational_quadrature(1)[0].float()
        num_rotations, (num_atoms, max_neighbors) = rotations.shape[0], neighbor_matrix.shape
        stacked = rotate_neighbors(prepared, rotations)

        assert stacked.geometry_features.shape == (num_rotations * num_atoms, max_neighbors, 4)
        assert stacked.attention_bias.shape[0] == num_rotations * num_atoms
        features = stacked.geometry_features.view(num_rotations, num_atoms, max_neighbors, 4)
        expected = torch.einsum("rab,nkb->rnka", rotations, prepared.geometry_features[..., :3])
        torch.testing.assert_close(features[..., :3], expected)
        torch.testing.assert_close(
            features[..., 3], prepared.geometry_features[..., 3].expand(num_rotations, -1, -1)
        )
        torch.testing.assert_close(
            stacked.cutoff_factors.view(num_rotations, num_atoms, max_neighbors),
            prepared.cutoff_factors.expand(num_rotations, -1, -1),
        )

        # Each copy's reverse index stays inside that copy and is an involution.
        reverse = stacked.reverse_index.long()
        slots_per_copy = num_atoms * max_neighbors
        assert stacked.reverse_index.dtype == torch.int32
        assert torch.equal(reverse[reverse], torch.arange(reverse.numel()))
        copies = torch.arange(reverse.numel()) // slots_per_copy
        assert torch.equal(reverse // slots_per_copy, copies)
        torch.testing.assert_close(
            reverse.view(num_rotations, -1) % slots_per_copy,
            prepared.reverse_index.long().expand(num_rotations, -1),
        )

    def test_gradients_flow_to_input_vectors(self):
        species = torch.tensor([0, 0], dtype=torch.int32)
        neighbor_matrix = torch.tensor([[1], [0]], dtype=torch.int32)
        num_neighbors = torch.tensor([1, 1], dtype=torch.int32)
        vectors = torch.tensor([[[1.0, 0.2, 0.0]], [[-1.0, -0.2, 0.0]]], requires_grad=True)
        prepared = prepare_neighbor_data(
            species,
            neighbor_matrix,
            num_neighbors,
            vectors,
            None,
            cutoff=3.0,
            cutoff_width=0.5,
            cutoff_function="cosine",
        )
        stacked = rotate_neighbors(prepared, rotational_quadrature(2)[0].float())
        stacked.geometry_features[..., 0].sum().backward()
        assert vectors.grad is not None and torch.isfinite(vectors.grad).all()
