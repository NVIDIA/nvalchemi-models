# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MR17 public construction remains independent of optimized execution."""

from __future__ import annotations

import inspect

import pytest

from nvalchemi_models import load_model
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.models.mace import MACEConfig, MACEModel, _backends
from nvalchemi_models.models.mace._backends.fastf32 import base


@pytest.mark.parametrize(
    "factory",
    (MACEModel, MACEModel.from_checkpoint, MACEModel.from_construction, load_model),
)
def test_native_construction_has_no_backend_or_execution_selector(factory) -> None:
    parameters = inspect.signature(factory).parameters
    assert "inference_mode" not in parameters
    assert "mode" not in parameters


@pytest.mark.parametrize("mode", ("default", "fastf32"))
def test_legacy_checkpoint_selector_is_rejected_before_checkpoint_io(mode) -> None:
    with pytest.raises(TypeError, match="inference_mode"):
        MACEModel.from_checkpoint("/nonexistent/model.safetensors", inference_mode=mode)


def test_canonical_preparation_defaults_to_native_specialized_execution() -> None:
    parameters = inspect.signature(prepare_execution).parameters
    assert parameters["mode"].default == "canonical"
    assert parameters["state"].default == "specialized"


def test_no_legacy_loader_activation_boundary_is_restored() -> None:
    assert _backends.__all__ == ()
    assert not hasattr(_backends, "configure_inference_mode")
    assert not hasattr(_backends, "validate_inference_mode")
    assert not hasattr(base, "install_fastf32")
    config = MACEConfig(atomic_numbers=(1, 8))
    assert not hasattr(config, "inference_mode")
    assert not hasattr(config, "dtype")
