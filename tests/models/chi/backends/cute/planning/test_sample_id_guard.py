# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``OptimizedPipeline._check_dense_not_periodic``: a ``sample_id`` that indexes beyond the per-sample arrays (pbc / cell / dataset_id truncated to a bucket while the batch's sample_id was kept) raises a ValueError naming both counts, instead of an asynchronous CUDA index assert."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning.pipeline import OptimizedPipeline


def _call(sample_id: torch.Tensor, n_samples: int = 3):
    inputs = SimpleNamespace(
        pbc=torch.zeros(n_samples, 3, dtype=torch.bool),
        dataset_id=torch.zeros(n_samples, dtype=torch.int64),
        sample_id=sample_id,
    )
    self = SimpleNamespace(dense_live_datasets=torch.zeros(1, dtype=torch.bool), _dense_checked={})
    plan = SimpleNamespace(key=("k",), dense_dead=False)
    OptimizedPipeline._check_dense_not_periodic(self, inputs, plan)


def test_sample_id_beyond_the_per_sample_arrays_raises_a_named_error():
    with pytest.raises(ValueError, match=r"sample_id max 5 .* 3 per-sample entries"):
        _call(torch.tensor([0, 1, 5, -1], dtype=torch.int32))


def test_sample_id_inside_the_per_sample_arrays_passes():
    _call(torch.tensor([0, 1, 2, -1], dtype=torch.int32))
