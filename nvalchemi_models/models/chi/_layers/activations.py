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
"""The model's activation by name (the one in use: SiLU, ``ChiSettings.hidden_act``). Replaces transformers' ``ACT2FN`` table, whose
``"silu"`` entry is ``nn.functional.silu`` too (no parameters, so state dicts are unchanged)."""

from __future__ import annotations

from torch import nn

_ACTIVATIONS = {"silu": nn.SiLU, "swish": nn.SiLU}


def activation(name: str) -> nn.Module:
    """A new activation module for ``name`` (``silu`` / ``swish``)."""
    try:
        return _ACTIVATIONS[str(name)]()
    except KeyError:
        raise ValueError(
            f"activation {name!r} is not supported (known: {sorted(_ACTIVATIONS)})"
        ) from None
