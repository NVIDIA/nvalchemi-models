# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit backend selection for CPU SevenNet contract tests."""

from __future__ import annotations

import cuequivariance as cue
import pytest
import torch

from nvalchemi_models.models.sevennet import model as sevennet_model
from nvalchemi_models.nn._cueq.config import CueqConfig, make_cueq_config


@pytest.fixture
def naive_sevennet_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use CPU-capable kernels independently of CUDA extension availability."""

    def make_naive_config(
        dtype: torch.dtype, *, layout: str = "ir_mul", group: type = cue.O3
    ) -> CueqConfig:
        config = make_cueq_config(dtype, layout=layout, group=group)
        config.spherical_harmonics_method = "naive"
        config.tensor_product_method = "naive"
        return config

    monkeypatch.setattr(sevennet_model, "make_cueq_config", make_naive_config)
