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
"""Typed Chi construction data for native (nvalchemi-models) model reconstruction.

:class:`ChiConstruction` is the record a native checkpoint stores next to the weights: the model's frozen
:class:`~nvalchemi_models.models.chi._settings.ChiConfig` (architecture, heads, datasets, release presets) plus the serving fields that
change the numerics or the routing of a call (:class:`ChiServing`). It holds no tensors: ``ChiModel.from_construction`` builds
fresh weights and ``nvalchemi_models.load_model`` restores the saved ones. Pydantic only (no torch, no nvalchemi_models import).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_serializer

from nvalchemi_models.models.chi.config import ChiConfig

__all__ = ("ChiConstruction",)

CONSTRUCTION_VERSION = 1
# The registry id and the envelope's ``model_type``: ONE constant (open decision: the public family name, ``chi`` or another one,
#  design note section 8.1). Every writer and the registration read it from here.
MODEL_TYPE = "chi"


class ChiServing(BaseModel):
    """The run-time fields of a native model that change what a call computes or which head serves it.

    Attributes
    ----------
    high_precision : bool
        ``False`` (the default): bf16 linears and list attention, the fast numerics. Pass ``high_precision=True`` for
        energy-conserving MD and relaxation (three_term linears + six_term activations). It selects the numerics of both execution
        modes: the canonical torch path emulates them, the optimized path runs their kernels.
    preset : str or None
        The release preset (or member dataset) served (``ChiModel.select_preset`` / ``from_checkpoint(preset=)`` set it);
        ``None``: no default (a file with presets then needs one chosen before the first call).
    dense_periodic : {"plain", "image_sum"} or None
        The dense head group on a periodic sample: ``None`` takes the model record's ``dense_periodic`` (``plain`` refuses such a
        sample); ``image_sum`` runs the exact periodic image sum.
    linear_gemm_impl : {"torch", "bf16w"} or None
        The decoder-linear GEMM of the torch computation, as the release was trained and shipped with it (``None``: the package
        default ``torch``). Written only when set, so a record without it stays byte-identical.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    high_precision: bool = False
    preset: str | None = None
    dense_periodic: Literal["plain", "image_sum"] | None = None
    linear_gemm_impl: Literal["torch", "bf16w"] | None = None

    @model_serializer(mode="wrap")
    def _written_only_when_set(self, handler):
        out = handler(self)
        if out.get("linear_gemm_impl") is None:
            out.pop("linear_gemm_impl", None)
        return out


class ChiConstruction(BaseModel):
    """Versioned data needed to build a fresh Chi native model.

    Attributes
    ----------
    construction_version : 1
        Version of this record's layout.
    model : ChiConfig
        The model's frozen construction record (the same one ``ChiSettings.construction`` carries).
    serving : ChiServing
        Precision class, kernel / reference selection and the default preset.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    construction_version: Literal[1] = CONSTRUCTION_VERSION
    model: ChiConfig
    serving: ChiServing = ChiServing()
