# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact shared capability declarations for FastF32 families."""

import pytest

from nvalchemi_models._kernels.fastf32 import registry
from nvalchemi_models._kernels.fastf32.linear import _registry as linear


def test_shared_linear_backends_use_named_exact_capabilities():
    assert getattr(registry, "SM80", None) == (8, 0)
    assert getattr(registry, "SM90", None) == (9, 0)
    assert linear.supported_capabilities() == (registry.SM80, registry.SM90)
    assert linear.get_backend_for_capability(registry.SM80).name == "sm80"
    assert linear.get_backend_for_capability(registry.SM90).name == "sm90"
    with pytest.raises(RuntimeError, match="no native backend for sm_86"):
        linear.get_backend_for_capability((8, 6))
