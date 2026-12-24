# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chi changes no process-wide numerics: building a model and running its canonical call leave the caller's float32 matmul precision,
TF32 flags and cuBLAS environment as they were (the precision the optimized execution needs is the caller's to set, see
``_backends.cute.activation.require_fp32_matmul``)."""

from __future__ import annotations

import os

import torch

from nvalchemi_models.models.chi.model import ChiModel
from tests._support.families.chi import _config
from tests.models.chi.model.inputs.test_native_model import _inputs

_ENV = ("NVIDIA_TF32_OVERRIDE", "CUBLAS_EMULATE_SINGLE_PRECISION")


def _state():
    return (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        tuple(os.environ.get(k) for k in _ENV),
    )


def test_model_build_and_canonical_call_leave_the_process_numerics_alone(monkeypatch):
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")  # a caller's own choice
    try:
        before = _state()
        model = ChiModel(_config(), device="cpu")
        assert _state() == before
        model(_inputs())
        assert _state() == before
    finally:
        torch.set_float32_matmul_precision(prev)
