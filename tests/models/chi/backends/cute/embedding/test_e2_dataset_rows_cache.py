# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FUSED_EMBEDDING forward ``_dataset_rows``: any number of weight sets may be live in one process, and a weight set's gathered rows are a stable tensor (a captured CUDA graph holds a raw pointer into it)."""

from __future__ import annotations

import gc

import torch

from nvalchemi_models.models.chi._backends.cute.embedding import fused as fused_embedding


def _weights(seed: int, groups: int = 3, d: int = 8) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "dataset_embedding.weight": torch.randn(groups, d, generator=g),
        "dataset_to_group": torch.tensor([0, 1, 2, 1, 0], dtype=torch.long),
    }


def _rows(w: dict) -> torch.Tensor:
    return fused_embedding._dataset_rows(w, 5, 8, torch.device("cpu"))


def test_a_second_weight_set_leaves_the_first_ones_rows_alone():
    wa, wb = _weights(1), _weights(2)
    ra = _rows(wa)
    a_values, a_ptr = ra.clone(), ra.data_ptr()
    rb = _rows(wb)
    assert rb.data_ptr() != a_ptr and not torch.equal(rb, ra)
    ra2 = _rows(wa)  # the SAME tensor object: whatever a graph captured is still valid
    assert ra2 is ra and ra2.data_ptr() == a_ptr
    assert torch.equal(ra2, a_values)
    assert torch.equal(ra2, wa["dataset_embedding.weight"][wa["dataset_to_group"]])


def test_a_new_version_of_the_same_weights_regathers_in_place():
    wa = _weights(3)
    ra = _rows(wa)
    ptr = ra.data_ptr()
    wa["dataset_embedding.weight"].add_(1.0)  # an in-place update (version bump)
    ra2 = _rows(wa)
    assert ra2 is ra and ra2.data_ptr() == ptr  # a captured graph sees the update
    assert torch.equal(ra2, wa["dataset_embedding.weight"][wa["dataset_to_group"]])


def test_entries_of_freed_weights_are_dropped():
    wa = _weights(4)
    _rows(wa)
    wb = _weights(5)
    _rows(wb)
    del wb
    gc.collect()
    wc = _weights(6)
    _rows(wc)  # the next insert drops the dead entries (wc stays alive, so its own entry is live)
    assert all(e[0] is None or e[0]() is not None for e in fused_embedding._DS_ROWS.values())


def test_no_dataset_embedding_gives_zero_rows():
    r = fused_embedding._dataset_rows({}, 4, 8, torch.device("cpu"))
    assert r.shape == (4, 8) and not r.any()
    assert fused_embedding._dataset_rows({}, 4, 8, torch.device("cpu")) is r
