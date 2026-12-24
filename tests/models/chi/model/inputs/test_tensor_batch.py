# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""``TensorBatch`` (the batch view of a field subset) packs exactly as the full batch it mirrors: same ``ChiBatch`` through ``adapt_input`` / ``pack_batch``."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from nvalchemi_models.models.chi._inputs.batch import ChiBatch
from nvalchemi_models.models.chi._inputs.packing import pack_batch
from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch
from tests.models.chi.conftest import make_tiny_atomistics, make_tiny_stacked_heads
from tests.models.chi.data import make_batch

_FIELDS = (
    "positions",
    "atomic_numbers",
    "cell",
    "pbc",
    "charge",
    "spin",
    "dataset_id",
    "fixed",
    "energy",
    "forces",
    "stress",
)


def _view(batch) -> TensorBatch:
    fields = {k: batch[k] for k in _FIELDS if k in batch}
    return TensorBatch({**fields, "batch_idx": batch.batch_idx, "batch_ptr": batch.batch_ptr})


def _same(a, b, where: str) -> None:
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape, where
        assert torch.equal(a, b) or (
            a.is_floating_point()
            and torch.equal(a.isnan(), b.isnan())
            and torch.equal(a.nan_to_num(), b.nan_to_num())
        ), where
    elif isinstance(a, dict):
        assert set(a) == set(b), where
        for k in a:
            _same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{where}[{i}]")
    else:
        assert a == b, where


def _same_pack(a: ChiBatch, b: ChiBatch) -> None:
    for f in dataclasses.fields(ChiBatch):
        _same(getattr(a, f.name), getattr(b, f.name), f.name)


def test_the_view_offers_the_batch_surface():
    batch = make_batch((2, 3, 4))
    view = _view(batch)
    assert (
        view.num_graphs == batch.num_graphs == 3
        and view.num_nodes == batch.num_nodes == 9
        and len(view) == 3
    )
    assert view.num_nodes_per_graph.tolist() == batch.num_nodes_per_graph.tolist() == [2, 3, 4]
    assert (
        view.positions is batch.positions and view.batch_idx is batch.batch_idx
    )  # a view: no copy
    assert "cell" in view and "nonsense" not in view and view["pbc"] is batch["pbc"]
    assert getattr(view, "nonsense", None) is None and view.cell is batch["cell"]
    assert dict(view)["charge"] is batch["charge"]
    with pytest.raises(AttributeError, match="read-only"):
        view.positions = batch.positions
    with pytest.raises(ValueError, match="batch_ptr"):
        TensorBatch(
            {
                "positions": batch.positions,
                "atomic_numbers": batch.atomic_numbers,
                "batch_idx": batch.batch_idx,
            }
        )


@pytest.mark.parametrize("pack_atoms", [None, 16])
def test_pack_batch_packs_the_view_as_the_full_batch(pack_atoms):
    batch = make_batch((2, 3, 4), dataset_ids=(0, 0, 0))
    kw = {"max_atoms_per_pack": pack_atoms or 4}
    _same_pack(pack_batch(batch, **kw), pack_batch(_view(batch), **kw))


def test_adapt_input_packs_the_view_as_the_full_batch():
    model = make_tiny_atomistics(make_tiny_stacked_heads()).eval()
    batch = make_batch((2, 3, 4), dataset_ids=(0, 0, 0))
    _same_pack(model.adapt_input(batch), model.adapt_input(_view(batch)))
