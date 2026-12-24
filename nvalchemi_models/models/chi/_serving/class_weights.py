# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The weight set both precision classes compute in bf16: canonical execution (the torch model) serves it too.

Path 2's resident layer pack is the bf16 rounding of the stored fp32 decoder weights (default-class: bf16 GEMMs; high-precision: three_term on bf16 W). On the STORED fp32 weights the torch
model of canonical execution (``release_bundles='reference'``) would compute a different function (measured on 5 WBM crystals: high-precision optimized execution - canonical execution =
0.2-1.8 meV/atom). :func:`round_class_weights` rounds them once, in place, with the definition the gates' oracles use.

The rule (``OptimizedOptions.canonical_weights``): ``"class"`` (the default, for any model) REPLACES them in place by their class-rounded values
(the model is mutated), so canonical and optimized execution compute the same function; ``"stored"`` keeps them untouched, at the cost of
canonical execution computing a different function than optimized execution. Shipped checkpoints store the fp32 master weights (the
trained parameters). A LoRA preset's adapter is folded into the masters in fp32 FIRST and the sum is rounded after (the function training
computed: the adapter adds to the fp32 master and the bf16 GEMM rounds the sum); rounding the masters before the fold computes a different
function, so the rounding is applied to the served model, never to the stored masters a later fold reads. Under ``"class"`` the rounding is
the defined semantics and loads silently; under ``"stored"``, :func:`class_rounding_change` measures the change and the loader warns once
(:class:`ClassWeightsWarning`) that canonical execution computes a different function than optimized execution.
"""

from __future__ import annotations

import torch

__all__ = [
    "CANONICAL_WEIGHTS",
    "ClassWeightsWarning",
    "class_rounding_change",
    "round_class_weights",
]

CANONICAL_WEIGHTS = ("class", "stored")


class ClassWeightsWarning(UserWarning):
    """``canonical_weights='stored'`` on a model whose decoder-linear weights are not bf16 values: canonical execution computes with the
    stored values, optimized execution with their bf16 rounding."""


def _class_weights(model):
    """``(name, parameter)`` of every weight :func:`round_class_weights` rounds."""
    from nvalchemi_models.models.chi._layers.linear.layer_linear import LAYER_LINEAR_NAMES

    ids = {id(p): n for n, p in model.named_parameters()}
    for layer in model.model.layers:
        for parent in layer.modules():
            for name, lin in parent.named_children():
                w = getattr(lin, "weight", None)
                if name in LAYER_LINEAR_NAMES and w is not None:
                    yield ids.get(id(w), name + ".weight"), w
        w_dv = getattr(layer.self_attn, "dir_value_proj_weight", None)
        if w_dv is not None and w_dv.dtype != torch.float64:
            yield ids.get(id(w_dv), "dir_value_proj_weight"), w_dv


def class_rounding_change(model) -> tuple[int, float]:
    """How far the class weights are from their bf16 rounding: ``(tensors that change, max relative change max|w - bf16(w)| / max|w|)``.
    ``(0, 0.0)`` for bf16-representable weights; the shipped checkpoints store fp32 masters, which are not."""
    changed, worst = 0, 0.0
    with torch.no_grad():
        for _, w in _class_weights(model):
            d = (w - w.to(torch.bfloat16).to(w.dtype)).abs().max()
            if bool(d > 0):
                changed += 1
                worst = max(worst, float(d / w.abs().max().clamp_min(torch.finfo(w.dtype).tiny)))
    return changed, worst


def round_class_weights(model) -> list[str]:
    """Round, in place, the decoder-linear weights (``LAYER_LINEAR_NAMES`` children of every decoder layer: q / k / v / o / gate / up / down, ``rad_q`` / ``rad_k``)
    and every layer's ``dir_value_proj_weight`` (fp32 / bf16 parameters only; an fp64 one is left) to bf16 values (kept in their own dtype). Idempotent. Returns the rounded
    parameters' names. The fp32 stat tables, the embedding and the head are untouched."""
    rounded: list[str] = []
    with torch.no_grad():
        for name, w in _class_weights(model):
            w.copy_(w.to(torch.bfloat16).to(w.dtype))
            rounded.append(name)
    return rounded
