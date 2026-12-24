# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Gaussian RBF grid is frozen: persistent buffers."""

import torch

from nvalchemi_models.models.chi._geometry.disp_basis import GaussianRBF


def test_rbf_centers_are_persistent_buffers():
    rbf = GaussianRBF(16, 6.0)
    assert len(list(rbf.parameters())) == 0
    assert rbf.centers.requires_grad is False and rbf.log_width.requires_grad is False
    assert set(rbf.state_dict()) == {"centers", "log_width"}
    rbf.load_state_dict({k: v.clone() for k, v in rbf.state_dict().items()})


def test_rbf_keeps_the_uniform_grid_under_backward():
    rbf = GaussianRBF(8, 4.0)
    d = (torch.rand(20) * 4.0).requires_grad_()
    rbf(d).sum().backward()
    assert d.grad is not None
    assert torch.equal(rbf.centers, torch.linspace(0.0, 4.0, 8))
