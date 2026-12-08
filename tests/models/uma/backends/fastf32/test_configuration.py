# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Backend configuration must determine preparation without changing math policy."""

from dataclasses import replace

import pytest
import torch

from nvalchemi_models.models.uma._backends.fastf32 import activation
from nvalchemi_models.models.uma._kernels import _registry
from nvalchemi_models.models.uma._kernels._backend_contract import RadialFC3Schedule
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S


@pytest.mark.parametrize("capability", [(8, 0), (9, 0)])
def test_activation_uses_selected_backend_radial_fc3_schedule(monkeypatch, capability):
    backend = _registry.get_backend_for_capability(capability)
    schedule = RadialFC3Schedule(
        forward_block_k=32,
        backward_block_k=64,
        forward_cta_cap_per_sm=1,
        backward_cta_cap_per_sm=2,
    )
    backend = replace(backend, radial_fc3_schedule=schedule)
    monkeypatch.setattr(_registry, "get_backend", lambda _device: backend)

    assert activation._activation_options(torch.device("cuda:0"), UMA_S) == {
        "block_k": schedule.forward_block_k,
        "backward_block_k": schedule.backward_block_k,
        "forward_cta_cap_per_sm": schedule.forward_cta_cap_per_sm,
        "backward_cta_cap_per_sm": schedule.backward_cta_cap_per_sm,
    }


def test_activation_rejects_model_not_supported_by_selected_backend(monkeypatch):
    backend = _registry.get_backend_for_capability((9, 0))
    monkeypatch.setattr(_registry, "get_backend", lambda _device: backend)
    with pytest.raises(ValueError, match="sm90 does not support UMA spec 'uma-m'"):
        activation._activation_options(torch.device("cuda:0"), UMA_M)


@pytest.mark.parametrize(
    "override",
    [
        {"block_k": 64},
        {"scheduler_policy": "legacy"},
        {"forward_cta_cap_per_sm": 1},
        {"backward_cta_cap_per_sm": 1},
    ],
)
def test_sm90_rejects_unmaintained_conv1_schedules(override):
    policy = _registry.import_backend_component(
        _registry.get_backend_for_capability((9, 0)), "policy_module"
    )
    options = dict(
        spec=UMA_S,
        block_k=32,
        scheduler_policy="balanced",
        forward_cta_cap_per_sm=2,
        backward_cta_cap_per_sm=2,
    )
    with pytest.raises(ValueError, match="SM90 Conv1"):
        policy.validate_conv1_options(**(options | override))
