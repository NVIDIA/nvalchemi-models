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

"""Stacked-head spec vocabulary shared by the model builders, the config layer
AND the datapath: kind names plus the rules that must hold identically wherever a
head spec is read.

Import-free (no torch, no model package) so ``nvalchemi_models.models.chi.data`` and
``nvalchemi_models.models.chi._common.runconfig`` — both of which are torch-free at import time —
can consume the same names as ``nvalchemi_models.models.chi._heads.stacked`` /
``nvalchemi_models.models.chi.mcore.chi_heads``. ``nvalchemi_models.models.chi._heads.stacked`` re-exports these.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

DIRECT_STACKED_HEAD_KINDS = (
    "stacked_direct_energy_force",
    "stacked_direct_energy_force_stress",
)
GRADIENT_STACKED_HEAD_KINDS = (
    "stacked_gradient_energy_force",
    "stacked_gradient_energy_force_stress",
)
STACKED_HEAD_KINDS = DIRECT_STACKED_HEAD_KINDS + GRADIENT_STACKED_HEAD_KINDS


def validate_gradient_loss_weight_spec(
    spec: Mapping[str, Any] | None,
    *,
    prop: str,
    where: str,
) -> None:
    """The one rule for a gradient head's forces/stress normalizer.

    Gradient heads predict forces/stress in PHYSICAL units (autograd derivatives
    of the denormalized energy), so a normalizer here is not a prediction
    transform — it is only legal as a mean-0 LINEAR σ table driving the
    magnitude-arcsinh LOSS transform ``T(v)=v̂·asinh(‖v‖/σ)``. Anything else
    (arcsinh, non-zero mean) would have to transform the physical prediction.
    Every registered σ must additionally be finite and strictly positive, since
    it divides inside the arcsinh.

    Single-sourced because it is enforced at two layers on two spec shapes:
    ``nvalchemi_models.models.chi._common.runconfig.derive_heads_spec`` checks the supervision YAML during
    Hydra composition (fail before any torch object exists), and
    ``nvalchemi_models.models.chi._heads.stacked.validate_gradient_loss_weight_specs`` checks the
    builder input (which also covers hand-written ``heads:`` blocks that never
    pass through ``derive_heads_spec``). Both feed the NORMALIZED spec dict
    (``{"transform": ..., "dataset_stats": {ds: {"mean", "std"}}}``); ``where``
    is the caller's context for the error message.
    """
    if spec is None:
        return
    transform = str(spec.get("transform", "linear"))
    stats = spec.get("dataset_stats") or {}
    # σ divides inside asinh(‖v‖/σ): zero, negative, NaN or inf poisons the loss
    # (and its double-backward) with no shape error. Reject at the spec, which is
    # the one place both the Hydra layer and the builders pass through.
    bad_stds = [
        ds
        for ds, s in stats.items()
        if not (float(s["std"]) > 0.0 and math.isfinite(float(s["std"])))
    ]
    if bad_stds:
        raise ValueError(
            f"{where}: the {prop} normalizer's σ must be finite and strictly positive "
            f"— it divides inside asinh(‖v‖/σ). Got non-positive/non-finite std for "
            f"{bad_stds}."
        )
    bad_means = [ds for ds, s in stats.items() if float(s["mean"]) != 0.0]
    if transform == "linear" and not bad_means:
        return
    raise ValueError(
        f"{where}: the {prop} normalizer on a gradient head (direct_forces=false) "
        "must be a mean-0 LINEAR σ table — it drives the magnitude-arcsinh loss on "
        "the physical error, and predictions stay physical. Got "
        f"transform={transform!r}"
        + (f", non-zero means for {bad_means}" if bad_means else "")
        + ". Use transform: linear with mean: 0.0, or drop the normalizer."
    )


def slot_owned_dataset_names(
    explicit_datasets: Iterable[Any] | None,
    dataset_stats_by_prop: Iterable[Mapping[str, Any] | None],
) -> list[str]:
    """The one slot-ownership rule: a slot owns its explicit ``datasets``, else
    the FIRST non-empty per-property ``dataset_stats`` (energy → forces → stress).

    Correctness-critical because two layers ask this same question of the same
    slot in different representations: ``nvalchemi_models.models.chi._inputs.adapters._slot_datasets``
    decides where a dataset's TARGETS are routed, and
    ``nvalchemi_models.models.chi._heads.stacked.slot_owned_datasets`` (via ``build_dataset_to_slot``)
    decides which slot owns a sample's BACKWARD on the routed gradient path. If
    the two ever disagree, a dataset's force labels land on slot k while the
    backward calls that slot unowned — training a real target against a
    structurally-zero prediction, silently, with no shape error to catch it.

    So the pure rule lives here (stdlib-only, importable by both the torch-free
    datapath and both model builders) and each caller keeps only its own
    representation-specific extraction: raw YAML ``{prop}_normalizer`` mappings
    on the datapath side, ``SlotSpec`` attributes + normalized spec dicts on the
    model side. ``dataset_stats_by_prop`` MUST be in energy → forces → stress
    order — the fallback is order-sensitive.
    """
    explicit = [str(ds) for ds in (explicit_datasets or ())]
    if explicit:
        return explicit
    for stats in dataset_stats_by_prop:
        if stats:
            return [str(ds) for ds in stats]
    return []


__all__ = [
    "DIRECT_STACKED_HEAD_KINDS",
    "GRADIENT_STACKED_HEAD_KINDS",
    "STACKED_HEAD_KINDS",
    "slot_owned_dataset_names",
    "validate_gradient_loss_weight_spec",
]
