# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Radial and energy linears share one precision policy on native backends."""

from dataclasses import fields

import pytest

from nvalchemi_models.models.uma._kernels import _registry


@pytest.mark.parametrize("capability", [(8, 0), (9, 0)])
def test_radial_fc2_and_energy_head_have_no_architecture_policy(capability):
    backend = _registry.get_backend_for_capability(capability)
    assert not any("fc2" in field.name or field.name.endswith("_head") for field in fields(backend))
