# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture-independent FP16x3 weight packing (plain PyTorch, runs on any device).

Every backend consumes the same packed weights, so a model prepared once works
with whichever kernel the device selects.
"""

from __future__ import annotations

__all__ = ("pack_fp16x3_weights",)

import torch

# Scaled magnitudes stay below 2**_HI_EXP (FP16 max is 65504 < 2**16). Kernels
# use the same bound when they scale activation blocks.
_HI_EXP = 15


def pack_fp16x3_weights(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``weights [N, K]`` (FP32) into FP16 ``hi`` and ``lo`` components.

    Returns ``(hi, lo, inverse_scale)`` with
    ``hi + lo ~= weights * 2**scale_exponent`` per row and
    ``inverse_scale = 2**-scale_exponent`` (FP32, ``[N]``). The power-of-two
    scale keeps each scaled row's maximum magnitude below ``2**_HI_EXP``.
    ``weights`` is ``B.T`` for ``C = A @ B``: one row per output column.

    Parameters
    ----------
    weights : torch.Tensor
        Weight matrix ``B.T`` of shape ``(N, K)``, with one row per output column of ``A @ B``.

    Returns
    -------
    hi, lo : torch.Tensor
        Contiguous FP16 high and residual parts, each of shape ``(N, K)``.
    inverse_scale : torch.Tensor
        Contiguous FP32 inverse powers of two, one per weight row.
    """
    weights = weights.detach().float()
    row_max = weights.abs().amax(dim=1)
    _, max_exponent = torch.frexp(row_max)  # row_max < 2**max_exponent (0 for zero rows)
    scale_exponent = (_HI_EXP - max_exponent).clamp(-126, 126)
    scaled_weights = weights * torch.ldexp(torch.ones_like(row_max), scale_exponent)[:, None]
    hi = scaled_weights.half()
    lo = (scaled_weights - hi.float()).half()
    inverse_scale = torch.ldexp(torch.ones_like(row_max), -scale_exponent)
    return hi.contiguous(), lo.contiguous(), inverse_scale.contiguous()
