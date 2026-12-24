# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The periodic dense release route takes a dense head group of a multiple of 4 heads (the teacher's 12, the students' 4) and refuses the rest with the reason."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nvalchemi_models.models.chi._backends.cute.runtime import (
    PERIODIC_DENSE_HEADS_MULTIPLE,
    dense_heads_error,
)


@pytest.mark.parametrize("sizes", [(12, 12), (4, 4), (8, 8), (6, 12), (24, 4)])
def test_a_multiple_of_four_dense_heads_passes(sizes):
    assert dense_heads_error(SimpleNamespace(head_group_sizes_resolved=sizes)) is None


@pytest.mark.parametrize("sizes", [(4, 6), (8, 2), (1, 13), (4, 0)])
def test_other_dense_head_counts_are_refused_with_the_reason(sizes):
    msg = dense_heads_error(SimpleNamespace(head_group_sizes_resolved=sizes))
    assert (
        msg is not None
        and str(PERIODIC_DENSE_HEADS_MULTIPLE) in msg
        and str(sizes[-1]) in msg
        and "canonical execution serves"
        not in msg  # a typed refusal (code periodic_dense_heads), not a path-1 serve
    )


def test_a_config_without_head_groups_is_not_judged():
    assert dense_heads_error(None) is None
    assert dense_heads_error(SimpleNamespace(head_group_sizes_resolved=())) is None
