# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Precision of the dir-value READOUT GEMM (moments -> hidden, ``dir_value_proj_weight``): one decision for every HF path
that adds the readout to the attention output -- the fused list path (``_list_group_attention_fused``, single GPU and
the graph-parallel tray alike), the head-group path and the eager dense list path.

The precision CLASS decides it. :func:`dir_value_readout_mode` returns, per call:

* ``bf16`` -- under autocast: a bf16 weight copy x bf16 moments, fp32 accumulate (``F.linear`` on the bf16 operands, result
  cast up into the residual), as the autocast linears run.
* ``bf16w`` -- the high-precision class: the readout goes through the bf16w route with 3 activation terms exactly like
  every decoder linear (:func:`nvalchemi_models.models.chi._layers.linear.layer_linear.bf16w_linear`: bf16 weight ``W_b``, the fp32 moments
  split into 3 exact bf16 terms, exact bf16 products with fp32 accumulation). Its activation gradient is differentiable. The
  hidden path's ``o_proj`` is the class probe: a ``linear_gemm_impl: bf16w`` wrapper (``ChiServing(high_precision=True)``).
  The readout weight takes its gradient from the fp32 master (:func:`bf16w_linear`), as the decoder linears do.
* ``native`` -- every other path: plain fp32 / fp64 modules, the torch references, CPU tests without a class, an fp64
  readout weight (a reference): ``F.linear`` in the weight's dtype under the process's matmul settings.

The weight ``dir_value_proj_weight`` stays an fp32 Parameter (fp64 under ``.double``) in every mode.

Table (``attn.o_proj`` -> mode):

    autocast                                     bf16
    attention with ``bf16_backbone`` set         bf16
    Bf16wLayerLinear (high-precision inference)  bf16w
    fp64 weight; plain nn.Linear                 native

The graph-parallel tray reads the same modules, so it makes the same decision as one GPU.
"""

from __future__ import annotations

from typing import Any

import torch

from nvalchemi_models.models.chi._layers.linear.layer_linear import (
    Bf16wLayerLinear,
    bf16w_linear,
)


def readout_class(attn: Any) -> str:
    """``bf16w`` | ``native``: the class of ``attn``'s hidden path, read off its ``o_proj`` (see the module docstring's
    table); autocast and an fp64 weight are handled by :func:`dir_value_readout_mode`."""
    if isinstance(getattr(attn, "o_proj", None), Bf16wLayerLinear):
        return "bf16w"
    return "native"


def dir_value_readout_mode(attn: Any, w: torch.Tensor) -> str:
    """``bf16`` | ``bf16w`` | ``native`` for ``attn``'s readout of weight ``w`` (module docstring)."""
    if w.dtype == torch.float64:
        return "native"  # an fp64 model is a reference
    if torch.is_autocast_enabled(w.device.type) or getattr(attn, "bf16_backbone", False):
        return "bf16"  # the autocast linears and a bf16-backbone attention run bf16
    return readout_class(attn)


def _act_terms(attn: Any) -> tuple[int, int]:
    return tuple(getattr(getattr(attn, "o_proj", None), "act_terms", (3, 3)))  # type: ignore[return-value]


def dir_value_readout(attn: Any, x: torch.Tensor, w: torch.Tensor, mode: str) -> torch.Tensor:
    """The readout GEMM ``x @ w^T`` for :func:`dir_value_readout_mode`'s ``mode``: ``x`` / ``w`` already in the mode's
    dtype (bf16 for ``bf16``, fp32 for ``bf16w`` -- the route rounds the weight and splits the moments itself)."""
    if mode == "bf16w":
        tf, td = _act_terms(attn)
        return bf16w_linear(x, w, None, terms=tf, terms_dgrad=td)
    return torch.nn.functional.linear(x, w)
