# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-independent contracts for the paired MACE graph layout."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.mace._kernels.reciprocal_pairs import (
    canonicalize_reciprocal_full_coo,
    pair_major_edge_to_pair,
    pair_major_pair_to_edges,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs import (
    paired_graph as paired_graph_module,
)
from tests.models.mace.backends.fastf32.reciprocal_pairs._paired_graph_checks import (
    validate_pair_major_coo,
)


def test_production_graph_module_has_no_unused_half_coo_or_pair_major_helpers() -> None:
    assert not hasattr(paired_graph_module, "expand_half_filled_coo")
    assert not hasattr(paired_graph_module, "validate_pair_major_coo")


def test_cpu_path_does_not_initialize_the_compiled_int32_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep imports, CPU execution, and non-H100 tests free of compile setup."""
    full_edges = torch.tensor(((1, 0), (0, 1)), dtype=torch.int32)
    shifts = torch.zeros((2, 3), dtype=torch.int32)

    def reject_compile() -> None:
        raise AssertionError("CPU canonicalization must remain eager")

    monkeypatch.setattr(
        paired_graph_module,
        "_compiled_fixed_extent_pair_major_int32",
        reject_compile,
    )
    graph = canonicalize_reciprocal_full_coo(
        full_edges,
        shifts,
        validate_reciprocity=True,
    )

    assert validate_pair_major_coo(graph.edge_index, graph.shifts) == 1


def test_canonicalization_rejects_pair_counts_beyond_the_scan_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail before an int32 prefix rank could overflow."""
    full_edges = torch.tensor(((0, 1, 2, 3), (1, 0, 3, 2)), dtype=torch.int32)
    shifts = torch.zeros((4, 3), dtype=torch.int32)
    monkeypatch.setattr(paired_graph_module, "_INT32_PAIR_COUNT_LIMIT", 1)

    with pytest.raises(ValueError, match="int32-max physical pairs"):
        canonicalize_reciprocal_full_coo(
            full_edges,
            shifts,
            validate_reciprocity=False,
        )


def test_canonicalizes_ordinary_full_coo_without_reciprocal_lookup_state() -> None:
    """Accept source-grouped full COO and emit arithmetic reciprocal blocks."""
    full_edges = torch.tensor(
        ((2, 0, 1, 3, 1, 1), (1, 1, 2, 1, 0, 3)),
        dtype=torch.int32,
    )
    full_shifts = torch.tensor(
        (
            (0, 0, 0),
            (-1, 0, 0),
            (0, 0, 0),
            (0, 0, 0),
            (1, 0, 0),
            (0, 0, 0),
        ),
        dtype=torch.int32,
    )

    graph = canonicalize_reciprocal_full_coo(
        full_edges,
        full_shifts,
        validate_reciprocity=True,
    )

    assert graph.pair_count == 3
    assert validate_pair_major_coo(graph.edge_index, graph.shifts) == 3
    torch.testing.assert_close(
        graph.edge_index,
        torch.tensor(
            ((0, 1, 1, 1, 2, 3), (1, 2, 3, 0, 1, 1)),
            dtype=torch.int32,
        ),
    )
    torch.testing.assert_close(
        graph.shifts,
        torch.tensor(
            (
                (-1, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (1, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
            ),
            dtype=torch.int32,
        ),
    )


def test_hot_canonicalization_has_no_data_dependent_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep representative selection at the fixed full-list tensor extent."""
    full_edges = torch.tensor(
        ((2, 0, 1, 3, 1, 1), (1, 1, 2, 1, 0, 3)),
        dtype=torch.int32,
    )
    full_shifts = torch.tensor(
        (
            (0, 0, 0),
            (-1, 0, 0),
            (0, 0, 0),
            (0, 0, 0),
            (1, 0, 0),
            (0, 0, 0),
        ),
        dtype=torch.int32,
    )

    def reject_nonzero(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("hot canonicalization must not call torch.nonzero")

    monkeypatch.setattr(torch, "nonzero", reject_nonzero)
    graph = canonicalize_reciprocal_full_coo(
        full_edges,
        full_shifts,
        validate_reciprocity=False,
    )

    assert graph.pair_count == 3
    assert validate_pair_major_coo(graph.edge_index, graph.shifts) == 3


def test_aligned_int32_compaction_initializes_underfilled_representatives(monkeypatch) -> None:
    def poison_new_empty(self, shape):
        return self.new_full(shape, 12345)

    monkeypatch.setattr(torch.Tensor, "new_empty", poison_new_empty)
    edges = torch.tensor(((1, 2), (0, 0)), dtype=torch.int32)
    shifts = torch.ones((2, 3), dtype=torch.int32)
    paired_edges, paired_shifts = paired_graph_module._fixed_extent_pair_major_int32(edges, shifts)
    assert torch.count_nonzero(paired_edges).item() == 0
    assert torch.count_nonzero(paired_shifts).item() == 0


def test_hot_compaction_is_deterministic_and_preserves_shift_autograd() -> None:
    """The fixed sentinel row must not perturb selected values or gradients."""
    full_edges = torch.tensor(((1, 0), (0, 1)), dtype=torch.int32)
    full_shifts = torch.tensor(
        ((0.25, -0.5, 1.0), (-0.25, 0.5, -1.0)),
        dtype=torch.float64,
        requires_grad=True,
    )

    results = [
        canonicalize_reciprocal_full_coo(
            full_edges,
            full_shifts,
            validate_reciprocity=False,
        )
        for _ in range(5)
    ]
    for result in results[1:]:
        torch.testing.assert_close(result.edge_index, results[0].edge_index)
        torch.testing.assert_close(result.shifts, results[0].shifts)

    results[0].shifts.square().sum().backward()
    torch.testing.assert_close(
        full_shifts.grad,
        torch.tensor(
            ((0.0, 0.0, 0.0), (-1.0, 2.0, -4.0)),
            dtype=torch.float64,
        ),
    )


def test_pair_major_rebuild_preserves_cell_derivative() -> None:
    """Reordering integer unit shifts must preserve the stress cell derivative."""
    full_edges = torch.tensor(
        ((2, 0, 1, 3, 1, 1), (1, 1, 2, 1, 0, 3)),
        dtype=torch.int32,
    )
    full_shifts = torch.tensor(
        (
            (0, 0, 0),
            (-1, 0, 0),
            (0, 0, 0),
            (0, 0, 0),
            (1, 0, 0),
            (0, 0, 0),
        ),
        dtype=torch.int32,
    )
    cell_native = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
    cell_paired = cell_native.detach().clone().requires_grad_(True)

    native_loss = (full_shifts.to(torch.float64) @ cell_native).square().sum()
    paired = canonicalize_reciprocal_full_coo(
        full_edges,
        full_shifts,
        validate_reciprocity=True,
    )
    paired_loss = (paired.shifts.to(torch.float64) @ cell_paired).square().sum()
    native_loss.backward()
    paired_loss.backward()

    torch.testing.assert_close(paired_loss, native_loss)
    torch.testing.assert_close(cell_paired.grad, cell_native.grad)


def test_canonicalization_rejects_missing_reciprocal_even_when_counts_balance() -> None:
    """Prove the complete endpoint-and-shift multiset instead of only halving E."""
    full_edges = torch.tensor(
        ((0, 1, 2, 3), (1, 0, 3, 0)),
        dtype=torch.int32,
    )
    shifts = torch.zeros((4, 3), dtype=torch.int32)

    with pytest.raises(ValueError, match="exact reciprocal"):
        canonicalize_reciprocal_full_coo(
            full_edges,
            shifts,
            validate_reciprocity=True,
        )


def test_canonicalization_rejects_duplicated_zero_shift_self_edges() -> None:
    """A zero-shift self edge has no distinct reciprocal orientation."""
    duplicated_self_edges = torch.tensor(((0, 0), (0, 0)), dtype=torch.int32)
    zero_shifts = torch.zeros((2, 3), dtype=torch.int32)

    with pytest.raises(ValueError, match="exactly one canonical row"):
        canonicalize_reciprocal_full_coo(
            duplicated_self_edges,
            zero_shifts,
            validate_reciprocity=True,
        )


def test_canonicalization_handles_periodic_self_image_pairs() -> None:
    """Choose self-image representatives by the first nonzero shift component."""
    full_edges = torch.tensor(((4, 4), (4, 4)), dtype=torch.int32)
    shifts = torch.tensor(((-1, 0, 0), (1, 0, 0)), dtype=torch.int32)

    graph = canonicalize_reciprocal_full_coo(
        full_edges,
        shifts,
        validate_reciprocity=True,
    )

    assert graph.pair_count == 1
    torch.testing.assert_close(
        graph.shifts,
        torch.tensor(((1, 0, 0), (-1, 0, 0)), dtype=torch.int32),
    )


def test_metadata_matches_implicit_pair_arithmetic() -> None:
    """Make on-demand indices agree with the documented arithmetic layout."""
    edges = torch.tensor(((9, 5, 1, 4, 8, 6), (4, 8, 6, 9, 5, 1)), dtype=torch.int32)
    graph = canonicalize_reciprocal_full_coo(edges, torch.zeros((6, 3)), validate_reciprocity=True)

    directed_rows = torch.arange(6, dtype=torch.int64)
    expected_reverse = torch.where(directed_rows < 3, directed_rows + 3, directed_rows - 3)

    assert graph.pair_count == 3
    torch.testing.assert_close(
        pair_major_edge_to_pair(3, dtype=torch.int64, device=edges.device),
        directed_rows.remainder(3),
    )
    torch.testing.assert_close(
        pair_major_pair_to_edges(3, dtype=torch.int64, device=edges.device),
        torch.tensor(((0, 3), (1, 4), (2, 5)), dtype=torch.int64),
    )
    torch.testing.assert_close(
        graph.edge_index.index_select(1, expected_reverse),
        graph.edge_index.flip(0),
    )
    torch.testing.assert_close(
        graph.shifts.index_select(0, expected_reverse),
        -graph.shifts,
    )
    assert validate_pair_major_coo(graph.edge_index, graph.shifts) == 3


def test_float_shifts_preserve_dtype_and_gradients() -> None:
    """Checked full-COO reconstruction preserves Cartesian shift gradients."""
    edges = torch.tensor(((0, 2, 1, 2), (1, 2, 0, 2)), dtype=torch.int32)
    half_shifts = torch.tensor(
        ((0.25, -0.5, 1.0), (2.0, 0.0, -3.0)),
        dtype=torch.float64,
        requires_grad=True,
    )

    graph = canonicalize_reciprocal_full_coo(
        edges, torch.cat((half_shifts, -half_shifts)), validate_reciprocity=True
    )
    graph.shifts.square().sum().backward()

    assert graph.shifts.dtype == torch.float64
    assert graph.shifts.requires_grad
    torch.testing.assert_close(half_shifts.grad, 4.0 * half_shifts.detach())


@pytest.mark.parametrize(
    ("edges", "shifts", "error", "match"),
    (
        (torch.zeros((3, 2), dtype=torch.int32), torch.zeros((2, 3)), ValueError, "shape"),
        (torch.zeros((2, 2)), torch.zeros((2, 3)), TypeError, "must use int32"),
        (
            torch.zeros((2, 2), dtype=torch.int32),
            torch.zeros((3, 3)),
            ValueError,
            "num_directed_edges",
        ),
        (
            torch.zeros((2, 2), dtype=torch.int32),
            torch.zeros((2, 3), dtype=torch.bool),
            TypeError,
            "floating-point or signed-integer",
        ),
        (
            torch.zeros((2, 2), dtype=torch.int32),
            torch.zeros((2, 3), dtype=torch.uint8),
            TypeError,
            "floating-point or signed-integer",
        ),
    ),
)
def test_rejects_invalid_contracts(
    edges: torch.Tensor,
    shifts: torch.Tensor,
    error: type[Exception],
    match: str,
) -> None:
    """Reject malformed full-COO tensors before constructing metadata."""
    with pytest.raises(error, match=match):
        canonicalize_reciprocal_full_coo(edges, shifts, validate_reciprocity=True)
