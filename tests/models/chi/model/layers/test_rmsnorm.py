# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``rmsnorm``: the inference RMSNorm dispatcher behind ``ChiRMSNorm`` -- the torch fallback is exact (CPU, no cuDNN) and ``out_dtype`` casts."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._layers import rmsnorm
from nvalchemi_models.models.chi._network import ChiRMSNorm


def test_module_falls_back_on_cpu():
    """CPU (no cuDNN): ChiRMSNorm is exactly nn.RMSNorm, in eval and in train."""
    torch.manual_seed(2)
    m = ChiRMSNorm(16, eps=1e-6)
    with torch.no_grad():
        m.weight.add_(0.1 * torch.randn(16))
    x = torch.randn(3, 5, 16)
    ref = torch.nn.functional.rms_norm(x, (16,), m.weight, 1e-6)
    assert not rmsnorm.cudnn_available(x)
    torch.testing.assert_close(rmsnorm.rms_norm(x, m.weight, 1e-6), ref, rtol=0, atol=0)
    torch.testing.assert_close(m.eval()(x), ref, rtol=0, atol=0)
    torch.testing.assert_close(m.train()(x), ref, rtol=0, atol=0)


def test_module_out_dtype_fallback():
    """``out_dtype`` on the module: the torch fallback casts; None keeps the input dtype."""
    torch.manual_seed(3)
    m = ChiRMSNorm(16, eps=1e-6).eval()
    x = torch.randn(2, 5, 16)
    ref = torch.nn.functional.rms_norm(x, (16,), m.weight, 1e-6)
    assert m(x).dtype == torch.float32
    m.out_dtype = torch.bfloat16
    y = m(x)
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y.float(), ref, rtol=2e-2, atol=2e-2)
    m.out_dtype = None
    torch.testing.assert_close(m(x), ref, rtol=0, atol=0)
