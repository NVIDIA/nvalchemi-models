# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A runtime cache on the config (``_dense_head_table``) must not reach ``to_dict`` / ``config.json``."""

from __future__ import annotations

import json

import torch

from tests.models.chi.conftest import _tiny_chi_config_kwargs


def test_dense_head_table_is_not_serialised():
    from nvalchemi_models.models.chi._settings import ChiSettings

    cfg = ChiSettings(**_tiny_chi_config_kwargs())
    object.__setattr__(cfg, "_dense_head_table", torch.tensor([True, False]))
    d = cfg.to_dict()
    assert "_dense_head_table" not in d
    json.dumps(d, default=str)
    assert ChiSettings(**d).to_dict() == d
