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

"""
Weight initialization for the Chi backbone and stacked heads: PyTorch's constructor init on the backbone (biases
zeroed), xavier-uniform (gain 1) per stacked-head slot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from nvalchemi_models.models.chi._settings import ChiSettings


def init_backbone_weights(root: nn.Module, cfg: ChiSettings) -> None:
    """Backbone init under ``root`` (heads init themselves): PyTorch's constructor init already ran; zero the
    Linear biases (fairchem's ``init_linear_weights`` convention). ``cfg`` is unused."""
    for m in root.modules():
        if isinstance(m, nn.Linear) and m.bias is not None:
            m.bias.data.zero_()


def init_stacked_head_weights(head, cfg: ChiSettings) -> None:
    """Per-slot init for ``BatchedHeadStack`` Parameters: each ``(K, in, out)`` slot is xavier-uniform (gain 1) through
    a temporary ``nn.Linear(in, out)`` whose transposed weight is copied in (the bare Parameters never pick up
    PyTorch's per-module init); the down bias is zeroed. ``cfg`` is unused."""

    def _init_slot(t: torch.Tensor) -> None:
        tmp = nn.Linear(t.shape[0], t.shape[1], bias=False)
        nn.init.xavier_uniform_(tmp.weight, gain=1.0)
        with torch.no_grad():
            t.copy_(tmp.weight.t())  # nn.Linear stores (out, in); we use (in, out).

    with torch.no_grad():
        for k in range(head.num_slots):
            _init_slot(head.gate_W[k])
            _init_slot(head.up_W[k])
            _init_slot(head.down_W[k])
        head.down_b.zero_()
