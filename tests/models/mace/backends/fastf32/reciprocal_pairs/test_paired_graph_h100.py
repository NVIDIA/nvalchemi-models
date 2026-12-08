# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80/SM90 contracts for dynamic compiled MACE full-COO canonicalization."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.mace._kernels.reciprocal_pairs import (
    canonicalize_reciprocal_full_coo,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs import (
    paired_graph as paired_graph_module,
)
from tests.models.mace.backends.fastf32.reciprocal_pairs._paired_graph_checks import (
    validate_pair_major_coo,
)


def compilation_snapshot() -> dict[str, int]:
    """Observe compiler reuse without importing benchmark or campaign code."""
    from torch._dynamo.utils import counters, guard_failures

    return {
        "unique_graphs": int(counters["stats"].get("unique_graphs", 0)),
        "guard_failure_count": sum(len(failures) for failures in guard_failures.values()),
        "recompiles_if_reported": sum(group.get("recompiles", 0) for group in counters.values()),
    }


def reset_compilation_observers() -> None:
    """Clear observation only, preserving the compiled callable cache."""
    from torch._dynamo.utils import clear_compilation_metrics, counters, guard_failures

    counters.clear()
    clear_compilation_metrics()
    guard_failures.clear()


_ARCHITECTURE_CASES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)


@pytest.fixture(params=_ARCHITECTURE_CASES)
def paired_graph_device(request: pytest.FixtureRequest) -> torch.device:
    """Select one exact architecture supported by the compiled canonicalizer."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    expected_capability = request.param
    if capability != expected_capability:
        pytest.skip(
            f"requires exact sm_{expected_capability[0]}{expected_capability[1]}, "
            f"found sm_{capability[0]}{capability[1]}"
        )
    return device


def _ordinary_full_graph(
    pair_count: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = torch.arange(pair_count, dtype=torch.int32, device=device)
    destination = source + pair_count
    forward = torch.stack((source, destination))
    full = torch.cat((forward.flip(0), forward), dim=1)
    forward_shifts = torch.stack(
        (
            source.remainder(3) - 1,
            source.remainder(5) - 2,
            source.remainder(7) - 3,
        ),
        dim=1,
    )
    full_shifts = torch.cat((-forward_shifts, forward_shifts), dim=0)
    permutation = torch.arange(2 * pair_count - 1, -1, -1, device=device)
    edges = full.index_select(1, permutation).contiguous()
    shifts = full_shifts.index_select(0, permutation).contiguous()
    return edges, shifts


def _legacy_pair_major(
    edges: torch.Tensor,
    shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    forward_edges, forward_shifts = paired_graph_module._fixed_extent_representatives(
        edges,
        shifts,
    )
    return (
        torch.cat((forward_edges, forward_edges.flip(0)), dim=1).contiguous(),
        torch.cat((forward_shifts, -forward_shifts), dim=0).contiguous(),
    )


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.slow
def test_dynamic_edge_counts_reuse_one_compiled_canonicalizer_graph(
    paired_graph_device: torch.device,
) -> None:
    """Compile once, then preserve exact order across an A/B/A edge sequence."""
    device = paired_graph_device
    torch._dynamo.reset()
    paired_graph_module._compiled_fixed_extent_pair_major_int32.cache_clear()
    edge_a, shifts_a = _ordinary_full_graph(67, device=device)
    edge_b, shifts_b = _ordinary_full_graph(84, device=device)
    expected_edges_a, expected_shifts_a = _legacy_pair_major(edge_a, shifts_a)
    expected_edges_b, expected_shifts_b = _legacy_pair_major(edge_b, shifts_b)

    reset_compilation_observers()
    result_a = canonicalize_reciprocal_full_coo(
        edge_a,
        shifts_a,
        validate_reciprocity=True,
    )
    torch.cuda.synchronize(device)
    cold = compilation_snapshot()
    assert int(cold["unique_graphs"]) <= 1
    assert int(cold["guard_failure_count"]) == 0

    reset_compilation_observers()
    result_b = canonicalize_reciprocal_full_coo(
        edge_b,
        shifts_b,
        validate_reciprocity=True,
    )
    returned_a = canonicalize_reciprocal_full_coo(
        edge_a,
        shifts_a,
        validate_reciprocity=True,
    )
    torch.cuda.synchronize(device)
    reused = compilation_snapshot()

    assert validate_pair_major_coo(result_a.edge_index, result_a.shifts) == 67
    assert validate_pair_major_coo(result_b.edge_index, result_b.shifts) == 84
    for result in (result_a, result_b, returned_a):
        assert result.edge_index.shape == (2, 2 * result.pair_count)
        assert result.edge_index.stride() == (4 * ((result.pair_count + 2) // 2), 1)
        for row in result.edge_index:
            assert row.is_contiguous()
            assert row.data_ptr() % 16 == 0
    assert result_a.shifts.is_contiguous()
    assert result_b.shifts.is_contiguous()
    torch.testing.assert_close(result_a.edge_index, expected_edges_a, rtol=0, atol=0)
    torch.testing.assert_close(result_a.shifts, expected_shifts_a, rtol=0, atol=0)
    torch.testing.assert_close(result_b.edge_index, expected_edges_b, rtol=0, atol=0)
    torch.testing.assert_close(result_b.shifts, expected_shifts_b, rtol=0, atol=0)
    torch.testing.assert_close(returned_a.edge_index, result_a.edge_index, rtol=0, atol=0)
    torch.testing.assert_close(returned_a.shifts, result_a.shifts, rtol=0, atol=0)
    assert int(reused["unique_graphs"]) == 0
    assert int(reused["guard_failure_count"]) == 0
    assert int(reused["recompiles_if_reported"] or 0) == 0


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.slow
def test_compiled_path_retains_exact_reciprocity_validation(
    paired_graph_device: torch.device,
) -> None:
    """Do not let the hot compiled path weaken the control-plane proof."""
    device = paired_graph_device
    edges, shifts = _ordinary_full_graph(17, device=device)
    edges = edges.clone()
    edges[0, 0] += 1

    with pytest.raises(ValueError, match="exact reciprocal"):
        canonicalize_reciprocal_full_coo(
            edges,
            shifts,
            validate_reciprocity=True,
        )
