# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The cuDNN RMSNorm wrapper must let activation checkpointing's early-stop exception through."""

from __future__ import annotations

import pytest
import torch
import torch.utils.checkpoint as tc

from nvalchemi_models.models.chi._layers import rmsnorm as cr


@pytest.mark.parametrize("exc", [tc._StopRecomputationError, tc.CheckpointError])
def test_checkpoint_control_exceptions_propagate(monkeypatch, exc):
    def boom(*_a, **_k):
        raise exc("stop")

    monkeypatch.setattr(cr._CudnnRMSNorm, "apply", staticmethod(boom))
    monkeypatch.setattr(cr, "_DISABLED_REASON", None)
    x = torch.randn(4, 128)
    w = torch.ones(128)
    with pytest.raises(exc):
        cr.cudnn_rms_norm(x, w, 1e-6)
    assert cr._DISABLED_REASON is None  # cuDNN stays enabled: nothing failed


def test_real_failure_still_falls_back(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("cuDNN refused the graph")

    monkeypatch.setattr(cr._CudnnRMSNorm, "apply", staticmethod(boom))
    monkeypatch.setattr(cr, "_DISABLED_REASON", None)
    x = torch.randn(4, 128)
    w = torch.ones(128)
    with pytest.warns(UserWarning, match="cuDNN rmsnorm disabled"):
        y = cr.cudnn_rms_norm(x, w, 1e-6)
    torch.testing.assert_close(y, torch.nn.functional.rms_norm(x, (128,), w, 1e-6))
    assert cr._DISABLED_REASON and "cuDNN refused" in cr._DISABLED_REASON


@pytest.mark.skipif(
    not (cr._HAVE and torch.cuda.is_available()), reason="needs the cuDNN frontend on a CUDA device"
)
def test_checkpointed_norm_recompute_end_to_end():
    """A checkpointed block that calls ``cudnn_rms_norm`` runs its recompute (early stop included) and matches eager."""
    torch.manual_seed(0)
    dev = torch.device("cuda")
    w = torch.ones(64, device=dev, requires_grad=True)
    lin = torch.nn.Linear(64, 64).to(dev)

    def block(x):
        return lin(cr.cudnn_rms_norm(x, w, 1e-6)).sin()

    x = torch.randn(8, 64, device=dev, requires_grad=True)
    y_ref = block(x).sum()
    (gx_ref,) = torch.autograd.grad(y_ref, x)
    y = tc.checkpoint(block, x, use_reentrant=False).sum()
    (gx,) = torch.autograd.grad(y, x)
    torch.testing.assert_close(gx, gx_ref)
    assert cr._DISABLED_REASON is None
