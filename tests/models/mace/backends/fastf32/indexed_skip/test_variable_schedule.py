# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment-only coverage for padded MACE schedule generation."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from nvalchemi_models.models.mace._kernels.indexed_skip.plan import _task_rows
from nvalchemi_models.models.mace._kernels.indexed_skip.variable_schedule import _build_skip_tables


def test_variable_task_capacity_depends_only_on_metadata_under_fake_tensor():
    with FakeTensorMode():
        for rows in (63, 131, 259):
            routes = torch.empty(rows, device="cuda", dtype=torch.int32)
            boundaries = torch.empty(5, device="cuda", dtype=torch.int32)
            components = torch.empty((4, 2, 3), device="cuda", dtype=torch.int32)
            permutation, f0, b0, f1, b1 = _build_skip_tables(
                routes, boundaries, components, [2, 2, 1, 1], [2, 2, 1, 1]
            )
            capacity = (rows + 63 * 4) // 64
            assert permutation.shape == (rows,)
            assert [t.shape for t in (f0, b0, f1, b1)] == [(capacity * n, 5) for n in (2, 2, 1, 1)]
            assert all(t.dtype == torch.int32 for t in (permutation, f0, b0, f1, b1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_variable_real_prefix_and_safe_padding_for_changed_orders():
    flat = ((0, 0, 0), (64, 64, 1))
    narrow = ((0, 0, 0),)
    components = torch.tensor(
        [flat, flat, narrow + ((0, 0, 0),), narrow + ((0, 0, 0),)],
        device="cuda",
        dtype=torch.int32,
    )
    boundaries = torch.arange(5, device="cuda", dtype=torch.int32)
    inputs = ([3, 0] * 65 + [3], [1] * 61 + [3] * 63 + [0, 2, 3, 0, 2, 3, 0])
    snapshots = []
    for values in inputs:
        routes = torch.tensor(values, device="cuda", dtype=torch.int32)
        actual = _build_skip_tables(routes, boundaries, components, [2, 2, 1, 1], [2, 2, 1, 1])
        expected_perm = sorted(range(len(values)), key=values.__getitem__)
        assert actual[0].tolist() == expected_perm
        counts = tuple(values.count(route) for route in range(4))
        for desc, groups, table in zip(
            (flat, flat, narrow, narrow), (2, 2, 1, 1), actual[1:], strict=True
        ):
            kwargs = tuple(
                SimpleNamespace(source_offset=src, destination_offset=dst, local_group=group)
                for src, dst, group in desc
            )
            expected, _ = _task_rows(counts, kwargs, groups_per_route=groups)
            assert list(map(tuple, table[: len(expected)].tolist())) == expected
            assert not table[len(expected) :].count_nonzero().item()
        snapshots.append((actual, [t.clone() for t in actual]))
    for actual, frozen in snapshots:
        assert all(torch.equal(a, b) for a, b in zip(actual, frozen, strict=True))
