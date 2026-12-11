# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools

import pytest
import torch

from nvalchemi_models.models.pet._neighbors import (
    adaptive_cutoffs_grid,
    adaptive_cutoffs_solver,
    pack_neighbor_data,
    permute_rows,
    prepare_neighbor_data,
    reverse_neighbor_slots,
    select_adaptive_neighbors,
    select_adaptive_neighbors_capped,
)


def _neighbor_matrix(
    positions: torch.Tensor,
    cell: torch.Tensor | None,
    cutoff: float,
    *,
    extra_padding: int = 2,
    width: int | None = None,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a full, row-shuffled, padded neighbor matrix by brute force.

    Returns the N-padded neighbor indices and neighbor-minus-central vectors
    (zero on padding).
    """
    num_atoms = positions.shape[0]
    images = [(0, 0, 0)] if cell is None else list(itertools.product(range(-2, 3), repeat=3))
    generator = torch.Generator().manual_seed(seed)
    rows: list[list[tuple[int, torch.Tensor]]] = []
    for i in range(num_atoms):
        row = []
        for j in range(num_atoms):
            for image in images:
                shift = (
                    torch.zeros(3)
                    if cell is None
                    else torch.tensor(image, dtype=torch.float32) @ cell
                )
                vector = positions[j] + shift - positions[i]
                distance = float(vector.norm())
                if 0.0 < distance < cutoff:
                    row.append((j, vector))
        order = torch.randperm(len(row), generator=generator).tolist()
        rows.append([row[index] for index in order])

    max_neighbors = max(len(row) for row in rows) + extra_padding
    if width is not None:
        assert width >= max_neighbors - extra_padding
        max_neighbors = width
    neighbors = torch.full((num_atoms, max_neighbors), num_atoms, dtype=torch.int32)
    vectors = torch.zeros(num_atoms, max_neighbors, 3)
    for i, row in enumerate(rows):
        for k, (j, vector) in enumerate(row):
            neighbors[i, k] = j
            vectors[i, k] = vector
    return neighbors, vectors


def _assert_valid_reverse(neighbors: torch.Tensor, vectors: torch.Tensor, reverse: torch.Tensor):
    num_atoms, max_neighbors = neighbors.shape
    flat_slots = torch.arange(num_atoms * max_neighbors)
    is_padding = (neighbors >= num_atoms).flatten()
    rows = flat_slots // max_neighbors
    reverse = reverse.long()

    assert reverse.shape == (num_atoms * max_neighbors,)
    # A permutation that is its own inverse.
    assert torch.equal(reverse[reverse], flat_slots)
    # Padded slots map to themselves; real slots never map to padding.
    assert torch.equal(reverse[is_padding], flat_slots[is_padding])
    assert not is_padding[reverse[~is_padding]].any()
    # The partner of i -> j lives in row j and points back to i.
    flat_neighbors = neighbors.flatten().long()
    real = ~is_padding
    assert torch.equal(rows[reverse[real]], flat_neighbors[real])
    assert torch.equal(flat_neighbors[reverse[real]], rows[real])
    # Its vector is the exact opposite (same periodic image, reversed).
    flat_vectors = vectors.flatten(0, 1)
    torch.testing.assert_close(flat_vectors[reverse[real]], -flat_vectors[real])


class TestReverseNeighborSlots:
    def test_molecule(self):
        positions = torch.tensor([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]])
        neighbors, vectors = _neighbor_matrix(positions, None, cutoff=2.0)
        reverse = reverse_neighbor_slots(neighbors, vectors)
        assert reverse.dtype == torch.int32
        _assert_valid_reverse(neighbors, vectors, reverse)

    def test_small_periodic_cell_with_repeated_images(self):
        # The cutoff exceeds the cell length, so every pair appears through
        # several images and every atom sees images of itself.
        cell = torch.tensor([[2.5, 0.0, 0.0], [0.3, 2.7, 0.0], [0.1, 0.2, 2.9]])
        positions = torch.tensor([[0.1, 0.2, 0.3], [1.3, 1.1, 1.6]])
        neighbors, vectors = _neighbor_matrix(positions, cell, cutoff=3.2)
        counts = (neighbors < 2).sum(dim=1)
        assert int((neighbors[0, : counts[0]] == 1).sum()) > 1
        assert int((neighbors[0, : counts[0]] == 0).sum()) > 0
        _assert_valid_reverse(neighbors, vectors, reverse_neighbor_slots(neighbors, vectors))

    def test_tolerates_rounding_in_opposite_vectors(self):
        cell = torch.eye(3) * 3.0
        positions = torch.tensor([[0.2, 0.4, 0.1], [1.7, 1.2, 2.3], [2.6, 0.3, 1.1]])
        neighbors, vectors = _neighbor_matrix(positions, cell, cutoff=3.5, seed=3)
        noisy = vectors + 1e-5 * torch.randn(
            vectors.shape, generator=torch.Generator().manual_seed(1)
        )
        noisy = torch.where((neighbors < 3)[..., None], noisy, 0.0)
        reverse = reverse_neighbor_slots(neighbors, noisy)
        _assert_valid_reverse(neighbors, vectors, reverse)

    def test_isolated_atom_and_empty_inputs(self):
        neighbors = torch.full((1, 3), 1, dtype=torch.int32)
        vectors = torch.zeros(1, 3, 3)
        assert reverse_neighbor_slots(neighbors, vectors).tolist() == [0, 1, 2]
        empty = reverse_neighbor_slots(torch.zeros(2, 0, dtype=torch.int32), torch.zeros(2, 0, 3))
        assert empty.shape == (0,) and empty.dtype == torch.int32

    def test_unpaired_slots_map_to_themselves(self):
        cell = torch.eye(3) * 3.0
        positions = torch.tensor([[0.2, 0.4, 0.1], [1.7, 1.2, 2.3], [2.6, 0.3, 1.1]])
        neighbors, vectors = _neighbor_matrix(positions, cell, cutoff=3.5)
        full = reverse_neighbor_slots(neighbors, vectors).long()
        # Drop one direction of a pair; its partner is left without a reverse.
        neighbors[0, 0] = 3
        vectors[0, 0] = 0.0
        partner = int(full[0])
        reverse = reverse_neighbor_slots(neighbors, vectors).long()
        assert int(reverse[partner]) == partner
        assert torch.equal(reverse[reverse], torch.arange(reverse.numel()))

    def test_reverse_slots_swap_pair_features(self):
        positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.2, 0.0]])
        neighbors, vectors = _neighbor_matrix(positions, None, cutoff=2.0)
        reverse = reverse_neighbor_slots(neighbors, vectors)
        # Encode each slot's own (row, neighbor) pair as its feature.
        rows = torch.arange(3)[:, None].expand_as(neighbors)
        features = torch.stack((rows, neighbors.long()), dim=-1).float()
        swapped = features.flatten(0, 1).index_select(0, reverse).view_as(features)
        real = neighbors < 3
        torch.testing.assert_close(swapped[real], features[real].flip(-1))

    def test_permute_rows_backward_is_a_gather(self):
        # Output rows 0..3 read source rows 4, -, 0, 2; source rows 1 and 3 are unread.
        index = torch.tensor([4, -1, 0, 2])
        inverse = torch.tensor([2, -1, 3, -1, 0])
        source = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        out = permute_rows(source, index, inverse)
        expected = source.index_select(0, index.clamp_min(0)) * (index >= 0)[:, None]
        assert torch.equal(out, expected)
        grad = torch.randn_like(out)
        (actual,) = torch.autograd.grad(out, source, grad, create_graph=True)
        (reference,) = torch.autograd.grad(expected, source, grad)
        assert torch.equal(actual, reference)
        # Differentiable to second order as well.
        torch.autograd.gradcheck(lambda x: permute_rows(x, index, inverse), (source,))
        torch.autograd.gradgradcheck(lambda x: permute_rows(x, index, inverse), (source,))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_has_no_host_sync(self):
        cell = torch.eye(3) * 3.0
        positions = torch.tensor([[0.2, 0.4, 0.1], [1.7, 1.2, 2.3], [2.6, 0.3, 1.1]])
        neighbors, vectors = _neighbor_matrix(positions, cell, cutoff=3.5)
        neighbors, vectors = neighbors.cuda(), vectors.cuda()
        reverse_neighbor_slots(neighbors, vectors)  # warm up lazy CUDA initialization
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            reverse = reverse_neighbor_slots(neighbors, vectors)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        _assert_valid_reverse(neighbors.cpu(), vectors.cpu(), reverse.cpu())

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_graph_capture_and_replay(self):
        cell = torch.eye(3) * 3.0
        positions = torch.tensor([[0.2, 0.4, 0.1], [1.7, 1.2, 2.3], [2.6, 0.3, 1.1]])
        neighbors, vectors = _neighbor_matrix(positions, cell, cutoff=3.5, width=48)
        static_neighbors, static_vectors = neighbors.cuda(), vectors.cuda()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            reverse_neighbor_slots(static_neighbors, static_vectors)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_reverse = reverse_neighbor_slots(static_neighbors, static_vectors)

        # Replay on a different structure with the same shapes.
        moved = positions + torch.tensor([[0.1, -0.2, 0.05], [0.0, 0.1, -0.1], [-0.1, 0.0, 0.2]])
        new_neighbors, new_vectors = _neighbor_matrix(moved, cell, cutoff=3.5, width=48, seed=5)
        static_neighbors.copy_(new_neighbors)
        static_vectors.copy_(new_vectors)
        graph.replay()
        torch.cuda.synchronize()
        _assert_valid_reverse(new_neighbors, new_vectors, static_reverse.cpu())

    @pytest.mark.slow
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_compiles_without_graph_breaks(self):
        cell = torch.eye(3) * 3.0
        positions = torch.tensor([[0.2, 0.4, 0.1], [1.7, 1.2, 2.3], [2.6, 0.3, 1.1]])
        neighbors, vectors = _neighbor_matrix(positions, cell, cutoff=3.5)
        compiled = torch.compile(reverse_neighbor_slots, fullgraph=True, dynamic=True)
        reverse = compiled(neighbors.cuda(), vectors.cuda())
        _assert_valid_reverse(neighbors, vectors, reverse.cpu())


# Two atoms in a small skewed cell: each sees many periodic images, so an
# adaptive cutoff keeps far fewer edges than the neighbor list holds.
_ADAPTIVE_CELL = torch.tensor([[2.6, 0.0, 0.0], [0.3, 2.8, 0.0], [0.2, 0.1, 3.0]])
_ADAPTIVE_POSITIONS = torch.tensor([[0.1, 0.2, 0.3], [1.4, 1.2, 1.7]])
_ADAPTIVE_SETTINGS = {
    "method": "solver",
    "num_neighbors_adaptive": 8.0,
    "max_cutoff": 5.0,
    "width": 1.0,
}


class TestPackNeighborData:
    @staticmethod
    def _packed(num_rows_extra: int = 3):
        cell = torch.eye(3) * 3.0
        positions = torch.tensor([[0.2, 0.4, 0.1], [1.7, 1.2, 2.3], [2.6, 0.3, 1.1]])
        neighbors, vectors = _neighbor_matrix(positions, cell, cutoff=3.5)
        num_neighbors = (neighbors < 3).sum(dim=1, dtype=torch.int32)
        prepared = prepare_neighbor_data(
            torch.tensor([0, 1, 1], dtype=torch.int32),
            neighbors,
            num_neighbors,
            vectors,
            None,
            cutoff=3.5,
            cutoff_width=0.5,
            cutoff_function="bump",
        )
        num_rows = int(num_neighbors.sum()) + num_rows_extra
        return prepared, num_neighbors, pack_neighbor_data(prepared, num_neighbors, num_rows)

    def test_rows_hold_valid_slots_in_atom_order(self):
        prepared, num_neighbors, packed = self._packed()
        valid = torch.arange(prepared.cutoff_factors.shape[1]) < num_neighbors[:, None]
        num_real = int(valid.sum())
        torch.testing.assert_close(
            packed.geometry_features[:num_real], prepared.geometry_features[valid]
        )
        assert torch.equal(packed.neighbor_species[:num_real], prepared.neighbor_species[valid])
        assert torch.equal(packed.edge_rows[valid], torch.arange(num_real))
        # Slack rows hold finite copies.
        assert packed.geometry_features.shape[0] == num_real + 3
        assert bool(torch.isfinite(packed.geometry_features).all())

    def test_reverse_rows_match_reverse_slots(self):
        prepared, num_neighbors, packed = self._packed()
        num_real = int(num_neighbors.sum())
        reverse = packed.reverse_index[:num_real]
        assert torch.equal(reverse[reverse], torch.arange(num_real))
        padded_reverse = prepared.reverse_index.long()
        valid = (torch.arange(prepared.cutoff_factors.shape[1]) < num_neighbors[:, None]).flatten()
        rows = packed.edge_rows.flatten()
        assert torch.equal(rows[padded_reverse[valid]], reverse)

    def test_token_layout_round_trips(self):
        prepared, num_neighbors, packed = self._packed()
        num_atoms, max_neighbors = prepared.cutoff_factors.shape
        num_buffer = num_atoms + packed.geometry_features.shape[0]
        buffer = torch.arange(num_buffer, dtype=torch.float32)[:, None]
        unpacked = buffer.index_select(0, packed.tokens.unpack_indices.flatten())
        repacked = unpacked.index_select(0, packed.tokens.pack_indices)
        num_real = num_atoms + int(num_neighbors.sum())
        torch.testing.assert_close(repacked[:num_real], buffer[:num_real])
        # Empty slots read their atom's central row, whose keys are masked.
        unpack = packed.tokens.unpack_indices
        empty = torch.arange(max_neighbors) >= num_neighbors[:, None]
        assert torch.equal(
            unpack[:, 1:][empty], torch.arange(num_atoms)[:, None].expand_as(empty)[empty]
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_has_no_host_sync(self):
        prepared, num_neighbors, _ = self._packed()
        prepared = type(prepared)(
            **{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in vars(prepared).items()}
        )
        num_neighbors = num_neighbors.cuda()
        pack_neighbor_data(prepared, num_neighbors, 40)  # warm up lazy CUDA initialization
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            pack_neighbor_data(prepared, num_neighbors, 40)
        finally:
            torch.cuda.set_sync_debug_mode("default")


def _adaptive_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a valid-prefix neighbor matrix, its row lengths, and vectors."""
    neighbors, vectors = _neighbor_matrix(_ADAPTIVE_POSITIONS, _ADAPTIVE_CELL, cutoff=5.0)
    return neighbors, (neighbors < 2).sum(dim=1, dtype=torch.int32), vectors


class TestAdaptiveNeighbors:
    @pytest.mark.parametrize(
        ("method", "width"),
        [
            (adaptive_cutoffs_solver, 1.0),
            (adaptive_cutoffs_grid, 1.0),
            (adaptive_cutoffs_grid, 0.5),
        ],
    )
    def test_cutoffs_match_reference(self, method, width):
        adaptive_cutoff = pytest.importorskip("metatrain.pet.modules.adaptive_cutoff")
        reference_method = {
            adaptive_cutoffs_solver: adaptive_cutoff.get_adaptive_cutoffs_solver,
            adaptive_cutoffs_grid: adaptive_cutoff.get_adaptive_cutoffs_grid,
        }[method]
        neighbors, _, vectors = _adaptive_inputs()
        valid = neighbors < 2
        weights = torch.tensor([0.7, 1.3])

        native_vectors = vectors.clone().requires_grad_(True)
        distances = torch.sqrt(native_vectors.square().sum(-1) + 1e-15)
        cutoffs = method(distances, valid, num_neighbors_adaptive=8.0, max_cutoff=5.0, width=width)
        (gradient,) = torch.autograd.grad((weights * cutoffs).sum(), native_vectors)

        reference_vectors = vectors.clone().requires_grad_(True)
        centers = torch.arange(2)[:, None].expand_as(valid)[valid]
        expected = reference_method(
            centers, reference_vectors[valid].norm(dim=-1) + 1e-15, 8.0, 2, 5.0, cutoff_width=width
        )
        (expected_gradient,) = torch.autograd.grad((weights * expected).sum(), reference_vectors)

        assert bool((cutoffs < 5.0).all())  # the target binds before the maximum
        torch.testing.assert_close(cutoffs, expected)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-4, atol=1e-6)

    def test_grid_cutoff_does_not_depend_on_the_batch(self):
        neighbors, _, vectors = _adaptive_inputs()
        distances = vectors.norm(dim=-1)
        valid = neighbors < 2
        settings = {"num_neighbors_adaptive": 8.0, "max_cutoff": 5.0, "width": 1.0}
        together = adaptive_cutoffs_grid(distances, valid, **settings)
        # A row with no neighbors has a very different weight scale.
        lonely = torch.cat((distances, torch.zeros_like(distances[:1])))
        lonely_valid = torch.cat((valid, torch.zeros_like(valid[:1])))
        alone = adaptive_cutoffs_grid(lonely, lonely_valid, **settings)
        torch.testing.assert_close(alone[:2], together)
        assert bool(torch.isfinite(alone).all())

    def test_keeps_exactly_the_edges_inside_pair_cutoffs(self):
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        selected = select_adaptive_neighbors_capped(
            neighbors, num_neighbors, vectors, None, capacity=64, **_ADAPTIVE_SETTINGS
        )
        assert not bool(selected.overflow.any())
        assert int(selected.num_neighbors.max()) < int(num_neighbors.min())

        distances = vectors.norm(dim=-1)
        valid = neighbors < 2
        atomic = adaptive_cutoffs_solver(
            distances,
            valid,
            num_neighbors_adaptive=8.0,
            max_cutoff=5.0,
            width=1.0,
        )
        safe = torch.where(valid, neighbors, 0).long()
        keep = valid & (distances <= 0.5 * (atomic[:, None] + atomic[safe]))
        assert torch.equal(selected.num_neighbors, keep.sum(dim=1, dtype=torch.int32))
        for row in range(2):
            count = int(selected.num_neighbors[row])
            kept = selected.matrix_distances[row, :count].sort().values
            torch.testing.assert_close(kept, distances[row][keep[row]].sort().values)

        # The pair cutoff is symmetric, so every kept edge keeps its reverse.
        width = selected.neighbor_matrix.shape[1]
        padded = torch.where(
            torch.arange(width)[None] < selected.num_neighbors[:, None],
            selected.neighbor_matrix,
            2,
        )
        compact_vectors = torch.where((padded < 2)[..., None], selected.matrix_vectors, 0.0)
        reverse = reverse_neighbor_slots(padded, compact_vectors)
        _assert_valid_reverse(padded, compact_vectors, reverse)

    def test_overflow_drops_weakest_edges_and_weights_out_unpaired_slots(self):
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        full = select_adaptive_neighbors_capped(
            neighbors, num_neighbors, vectors, None, capacity=64, **_ADAPTIVE_SETTINGS
        )
        capacity = int(full.num_neighbors.min()) - 1
        selected = select_adaptive_neighbors_capped(
            neighbors, num_neighbors, vectors, None, capacity=capacity, **_ADAPTIVE_SETTINGS
        )
        assert bool(selected.overflow.all())
        assert selected.neighbor_matrix.shape == (2, capacity)
        assert torch.equal(selected.num_neighbors, torch.full((2,), capacity, dtype=torch.int32))
        # The kept edges are the ones deepest inside their pair cutoffs.
        for row in range(2):
            depth = full.matrix_distances[row] - full.pair_cutoffs[row]
            deepest = depth[: int(full.num_neighbors[row])].sort().values[:capacity]
            kept = (selected.matrix_distances[row] - selected.pair_cutoffs[row]).sort().values
            torch.testing.assert_close(kept, deepest)

        prepared = prepare_neighbor_data(
            torch.zeros(2, dtype=torch.int32),
            selected.neighbor_matrix,
            selected.num_neighbors,
            selected.matrix_vectors,
            selected.matrix_distances,
            cutoff=selected.pair_cutoffs,
            cutoff_width=1.0,
            cutoff_function="bump",
        )
        reverse = prepared.reverse_index.long()
        assert torch.equal(reverse[reverse], torch.arange(reverse.numel()))
        unpaired = reverse == torch.arange(reverse.numel())
        factors = prepared.cutoff_factors.flatten()
        assert bool(unpaired.any())
        assert bool((factors[unpaired] == 0).all())

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_has_no_host_sync(self):
        neighbors, num_neighbors, vectors = (t.cuda() for t in _adaptive_inputs())
        select_adaptive_neighbors_capped(  # warm up lazy CUDA initialization
            neighbors, num_neighbors, vectors, None, capacity=16, **_ADAPTIVE_SETTINGS
        )
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            selected = select_adaptive_neighbors_capped(
                neighbors, num_neighbors, vectors, None, capacity=16, **_ADAPTIVE_SETTINGS
            )
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert selected.neighbor_matrix.shape == (2, 16)


def _exact_selection(neighbors, num_neighbors, vectors, **settings):
    """Run exact selection, then prepare and pack as the model does."""
    selected, num_rows = select_adaptive_neighbors(
        neighbors, num_neighbors, vectors, None, **{**_ADAPTIVE_SETTINGS, **settings}
    )
    prepared = prepare_neighbor_data(
        torch.zeros(neighbors.shape[0], dtype=torch.int32),
        selected.neighbor_matrix,
        selected.num_neighbors,
        selected.matrix_vectors,
        selected.matrix_distances,
        cutoff=selected.atomic_cutoffs,
        cutoff_width=1.0,
        cutoff_function="bump",
        append_padding_column=True,
    )
    return (
        selected,
        num_rows,
        prepared,
        pack_neighbor_data(prepared, selected.num_neighbors, num_rows),
    )


class TestExactAdaptiveNeighbors:
    def test_keeps_the_capped_edges_in_input_order(self):
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        capped = select_adaptive_neighbors_capped(
            neighbors, num_neighbors, vectors, None, capacity=64, **_ADAPTIVE_SETTINGS
        )
        selected, num_rows = select_adaptive_neighbors(
            neighbors, num_neighbors, vectors, None, **_ADAPTIVE_SETTINGS
        )
        # K' is the largest kept count and E the total.
        assert selected.neighbor_matrix.shape == (2, int(capped.num_neighbors.max()))
        assert torch.equal(selected.num_neighbors, capped.num_neighbors)
        assert num_rows == int(capped.num_neighbors.sum())
        assert not bool(selected.overflow.any())
        torch.testing.assert_close(selected.atomic_cutoffs, capped.atomic_cutoffs)

        for row in range(2):
            count = int(selected.num_neighbors[row])
            # The same edges, in the order of the input row.
            kept = selected.matrix_distances[row, :count]
            torch.testing.assert_close(
                kept.sort().values, capped.matrix_distances[row, :count].sort().values
            )
            matches = (selected.matrix_vectors[row, :count, None] == vectors[row, None]).all(-1)
            slots = matches.int().argmax(dim=1)
            assert bool(matches.any(dim=1).all())
            assert bool((slots[1:] > slots[:-1]).all())

    def test_flat_slots_are_the_retained_edges(self):
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        selected, num_rows, prepared, packed = _exact_selection(neighbors, num_neighbors, vectors)
        distances = vectors.norm(dim=-1)
        atomic = selected.atomic_cutoffs
        valid = neighbors < 2
        safe = torch.where(valid, neighbors, 0).long()
        keep = valid & (distances <= 0.5 * (atomic[:, None] + atomic[safe]))
        gather_slots, flat_slots = torch.ops.nvalchemi_pet.exact_adaptive_order(keep)
        assert torch.equal(flat_slots, keep.flatten().nonzero().squeeze(1))
        assert gather_slots.shape == selected.neighbor_matrix.shape
        # Packed rows hold exactly the retained edges, in flat input order.
        assert packed.geometry_features.shape == (num_rows, 4)
        torch.testing.assert_close(
            packed.geometry_features[:, :3], vectors.flatten(0, 1)[flat_slots]
        )

    def test_pack_and_unpack_maps_are_exact(self):
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        selected, num_rows, prepared, packed = _exact_selection(neighbors, num_neighbors, vectors)
        num_atoms, max_kept = selected.neighbor_matrix.shape
        # No slack rows: every packed row is a real edge, every edge is paired.
        reverse = packed.reverse_index
        assert reverse.shape == (num_rows,)
        assert torch.equal(reverse[reverse], torch.arange(num_rows))
        assert not bool((reverse == torch.arange(num_rows)).any())
        valid = torch.arange(max_kept) < selected.num_neighbors[:, None]
        assert bool((prepared.cutoff_factors[valid] > 0).all())
        # The token layout covers K' + 1 slots per atom and round-trips.
        unpack, pack = packed.tokens.unpack_indices, packed.tokens.pack_indices
        assert unpack.shape == (num_atoms, max_kept + 1)
        assert pack.shape == (num_atoms + num_rows,)
        buffer = torch.arange(num_atoms + num_rows, dtype=torch.float32)[:, None]
        repacked = buffer.index_select(0, unpack.flatten()).index_select(0, pack)
        torch.testing.assert_close(repacked, buffer)

    def test_periodic_reverse_pairs_survive(self):
        # Several images of the same pair inside the cutoff of the small cell.
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        selected, _, _, _ = _exact_selection(neighbors, num_neighbors, vectors)
        width = selected.neighbor_matrix.shape[1]
        padded = torch.where(
            torch.arange(width)[None] < selected.num_neighbors[:, None],
            selected.neighbor_matrix,
            2,
        )
        assert int((padded == 1).sum(dim=1)[0]) > 1  # multiple images of 0 -> 1
        compact_vectors = torch.where((padded < 2)[..., None], selected.matrix_vectors, 0.0)
        reverse = reverse_neighbor_slots(padded, compact_vectors, append_padding_column=True)
        _assert_valid_reverse(padded, compact_vectors, reverse)
        assert torch.equal(reverse, reverse_neighbor_slots(padded, compact_vectors))

    def test_exceeds_capped_limits_without_overflow(self):
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        full = select_adaptive_neighbors_capped(
            neighbors, num_neighbors, vectors, None, capacity=64, **_ADAPTIVE_SETTINGS
        )
        total = int(full.num_neighbors.sum())
        for limits in (
            {"capacity": int(full.num_neighbors.min()) - 1},  # per-atom cap
            {"capacity": 64, "num_rows": total - 3},  # shared edge budget
        ):
            capped = select_adaptive_neighbors_capped(
                neighbors, num_neighbors, vectors, None, **limits, **_ADAPTIVE_SETTINGS
            )
            assert bool(capped.overflow.any())
        selected, num_rows = select_adaptive_neighbors(
            neighbors, num_neighbors, vectors, None, **_ADAPTIVE_SETTINGS
        )
        assert num_rows == total
        assert not bool(selected.overflow.any())

    @pytest.mark.parametrize("all_padding", [True, False])
    def test_no_retained_edges(self, all_padding):
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        if all_padding:
            num_neighbors = torch.zeros_like(num_neighbors)
        # A tiny maximum cutoff keeps nothing even from full rows.
        settings = {} if all_padding else {"max_cutoff": 0.05, "width": 0.01}
        selected, num_rows, prepared, packed = _exact_selection(
            neighbors, num_neighbors, vectors, **settings
        )
        assert num_rows == 0
        # K' stays at two empty, masked slots (see exact_adaptive_order).
        assert selected.neighbor_matrix.shape == (2, 2)
        assert selected.num_neighbors.tolist() == [0, 0]
        assert prepared.attention_bias.shape == (2, 1, 1, 3)
        assert bool(torch.isneginf(prepared.attention_bias[..., 1:]).all())
        assert packed.geometry_features.shape == (0, 4)
        assert packed.reverse_index.shape == (0,)
        assert torch.equal(packed.tokens.unpack_indices, torch.tensor([[0, 0, 0], [1, 1, 1]]))
        assert torch.equal(packed.tokens.pack_indices, torch.tensor([0, 3]))

    def test_gradients_flow_to_input_vectors(self):
        neighbors, num_neighbors, vectors = _adaptive_inputs()
        weights = torch.rand(vectors.shape[:2], generator=torch.Generator().manual_seed(0))

        def energy(sizing):
            source = vectors.clone().requires_grad_(True)
            if sizing == "exact":
                _, _, prepared, _ = _exact_selection(neighbors, num_neighbors, source)
                factors = prepared.cutoff_factors
            else:
                selected = select_adaptive_neighbors_capped(
                    neighbors, num_neighbors, source, None, capacity=64, **_ADAPTIVE_SETTINGS
                )
                factors = prepare_neighbor_data(
                    torch.zeros(2, dtype=torch.int32),
                    selected.neighbor_matrix,
                    selected.num_neighbors,
                    selected.matrix_vectors,
                    selected.matrix_distances,
                    cutoff=selected.atomic_cutoffs,
                    cutoff_width=1.0,
                    cutoff_function="bump",
                ).cutoff_factors
            total = (factors.sum(dim=1) * weights[:, 0]).sum()
            return total, torch.autograd.grad(total, source)[0]

        exact, exact_gradient = energy("exact")
        capped, capped_gradient = energy("capped")
        torch.testing.assert_close(exact, capped)
        torch.testing.assert_close(exact_gradient, capped_gradient)

    @pytest.mark.slow
    def test_one_graph_for_changing_counts(self):
        neighbors, full_rows, vectors = _adaptive_inputs()

        def energy(source, num_neighbors):
            selected, num_rows = select_adaptive_neighbors(
                neighbors, num_neighbors, source, None, **_ADAPTIVE_SETTINGS
            )
            prepared = prepare_neighbor_data(
                torch.zeros(2, dtype=torch.int32),
                selected.neighbor_matrix,
                selected.num_neighbors,
                selected.matrix_vectors,
                selected.matrix_distances,
                cutoff=selected.atomic_cutoffs,
                cutoff_width=1.0,
                cutoff_function="bump",
                append_padding_column=True,
            )
            packed = pack_neighbor_data(prepared, selected.num_neighbors, num_rows)
            radii = packed.geometry_features[:, 3]
            paired = (radii * radii.index_select(0, packed.reverse_index)).sum()
            weights = prepared.attention_bias.exp().sum(dim=(1, 2, 3))
            return (prepared.cutoff_factors.sum(dim=1) * weights).sum() + paired

        cases = [
            (1.0, full_rows),
            (0.8, full_rows),  # denser: more candidates inside the maximum cutoff
            (1.0, full_rows // 2),  # shorter candidate lists
            (100.0, full_rows),  # every candidate beyond the maximum cutoff
            (1.0, torch.zeros_like(full_rows)),  # no candidates at all
        ]
        torch._dynamo.reset()
        compiled = torch.compile(energy, fullgraph=True, dynamic=False)
        sizes = set()
        for index, (scale, num_neighbors) in enumerate(cases):
            source = (vectors * scale).requires_grad_(True)
            expected = energy(source, num_neighbors)
            (expected_gradient,) = torch.autograd.grad(expected, source)
            with torch._dynamo.config.patch(error_on_recompile=index > 0):
                actual = compiled(source, num_neighbors)
            (gradient,) = torch.autograd.grad(actual, source)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(gradient, expected_gradient, rtol=1e-4, atol=1e-5)
            selected, num_rows = select_adaptive_neighbors(
                neighbors, num_neighbors, source.detach(), None, **_ADAPTIVE_SETTINGS
            )
            sizes.add((selected.neighbor_matrix.shape[1], num_rows))
        assert len(sizes) >= 3  # K' and E changed, including to no edges
        assert (2, 0) in sizes
