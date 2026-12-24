# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dataset_embedding_single_group``: a model whose datasets share ONE embedding group still builds the dataset-embedding table when
the field is set (a model cut to one head slot keeps that group's trained row, which the full model adds to every atom), and the field
is written only when set, so every other construction record stays byte-identical."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._network import has_dataset_embedding
from nvalchemi_models.models.chi._settings import ChiSettings
from tests.models.chi.conftest import (
    _tiny_chi_config_kwargs,
    make_synthetic_packed_batch,
    make_tiny_atomistics,
    set_seed,
)


def test_one_group_builds_the_table_only_when_set():
    off = ChiSettings(**_tiny_chi_config_kwargs())
    on = ChiSettings(**_tiny_chi_config_kwargs(), dataset_embedding_single_group=True)
    assert off.num_embedding_groups == on.num_embedding_groups == 1
    assert not has_dataset_embedding(off) and has_dataset_embedding(on)
    set_seed(0)
    assert make_tiny_atomistics().model.embed_tokens.dataset_embedding is None
    set_seed(0)
    emb = make_tiny_atomistics(
        dataset_embedding_single_group=True
    ).model.embed_tokens.dataset_embedding
    assert emb is not None and tuple(emb.weight.shape)[0] == 1


def test_the_single_row_feeds_every_atom():
    """The kept row is part of the function: changing it changes the energy."""
    set_seed(0)
    model = make_tiny_atomistics(dataset_embedding_single_group=True).eval()
    batch = make_synthetic_packed_batch()
    with torch.no_grad():
        model.model.embed_tokens.dataset_embedding.weight.zero_()
        e0 = model.predict(batch)["energy"]["energy"].clone()
        model.model.embed_tokens.dataset_embedding.weight.fill_(0.5)
        e1 = model.predict(batch)["energy"]["energy"]
    assert not torch.equal(e0, e1)


def test_written_only_when_set():
    off = ChiSettings(**_tiny_chi_config_kwargs())
    on = ChiSettings(**_tiny_chi_config_kwargs(), dataset_embedding_single_group=True)
    assert "dataset_embedding_single_group" not in off.to_dict()
    assert on.to_dict()["dataset_embedding_single_group"] is True
    assert "dataset_embedding_single_group" not in off.construction.model_dump(mode="json")
    assert on.construction.model_dump(mode="json")["dataset_embedding_single_group"] is True
    # the record round-trips
    assert ChiSettings.from_dict(on.to_dict()).dataset_embedding_single_group is True
    assert ChiSettings.from_dict(off.to_dict()).dataset_embedding_single_group is False
