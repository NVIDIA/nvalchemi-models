# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check gradient contexts before preparing energy-derived outputs."""

import torch


def require_derivative_grad_context() -> None:
    """Require gradient recording outside inference mode for energy derivatives."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Energy-derived outputs do not support torch.inference_mode().")
    if not torch.is_grad_enabled():
        raise RuntimeError(
            "Gradient recording is disabled. Energy-derived forces/stress require gradients. "
            "Remove torch.no_grad() or enable gradients around the complete calculation "
            "with torch.enable_grad()."
        )
