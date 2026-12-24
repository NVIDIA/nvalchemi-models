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

"""The dataset a domain-decomposed system runs as, chosen by preset NAME.

``dataset_id_of_preset(model, preset)`` is the id (in the model's own ``sorted(dataset_list)`` namespace) of the dataset the preset serves, resolved from the
model's config by name, never from an integer typed by the caller. A step carries ONE dataset per system and runs the loaded weights, so a preset that needs
more is refused (:class:`~.refusals.DomainPresetRefused`) instead of running another function than the one named:

* a LoRA-variant preset (``Preset.exclusive``) unless the model was loaded for that variant (its adapter folded into the weights; the base model of a
  checkpoint is not);
* a composition-routed preset (``+U`` for some structures, the plain head for the others): one call has one dataset.
"""

from __future__ import annotations

from typing import Any

from ..planning.route_report import record_refusal
from .refusals import DomainPresetRefused

__all__ = ["dataset_id_of_preset", "serving_module"]


def _loaded_variant(model: Any, potential: Any) -> str | None:
    """The LoRA variant whose adapter the weights ``model`` serves carry: a ``ChiModel`` serves the copy for its selected preset (its variant when the preset
    replaces the weights, else the base), a bare potential what its ``release_variant`` says."""
    selected = getattr(model, "served_preset", None) if hasattr(model, "_served_model") else None
    if selected is None:
        return getattr(potential, "release_variant", None)
    from nvalchemi_models.models.chi._presets import resolve_preset

    chosen = resolve_preset(potential.config, selected)
    return chosen.variant if chosen.exclusive else None


def serving_module(model: Any) -> Any:
    """The module a runtime built from ``model`` serves: for a ``ChiModel``, its serving module (the potential itself for a base preset, the copy with the
    preset's LoRA adapter folded in for a variant preset, so ``release_variant`` names what is loaded); anything else (a ``ChiForAtomisticsBase``, which has no
    serving copy) is returned as it is."""
    served = getattr(model, "_served_model", None)
    return served(reference=False) if callable(served) else getattr(model, "potential", model)


def dataset_id_of_preset(model: Any, preset: str, *, entry: str = "dataset_id_of_preset") -> int:
    """The dataset id of ``preset`` for ``model`` (a ``ChiModel`` or its ``potential``). Unknown preset names, a checkpoint without presets and a preset that
    admits no dispersion in this release raise :class:`~nvalchemi_models.models.chi._presets.PresetError`; a preset the domain-decomposed step cannot serve
    raises :class:`~.refusals.DomainPresetRefused`."""
    from nvalchemi_models.models.chi._presets import (
        PresetError,
        check_loaded_variant,
        resolve_preset,
    )

    potential = getattr(model, "potential", model)
    p = resolve_preset(potential.config, preset)
    if p.plain_dataset_id is not None:
        exc = DomainPresetRefused(
            f"{entry}: preset {p.name!r} routes each structure to the {p.dataset!r} head (+U) or the {p.plain_dataset!r} head (plain); a domain-decomposed "
            f"system runs one dataset: name the base preset {p.plain_dataset!r} or the +U dataset directly",
            code="preset_routed",
            entry=entry,
        )
        record_refusal(exc)
        raise exc
    try:
        check_loaded_variant(potential.config, _loaded_variant(model, potential), p)
    except PresetError as error:
        exc = DomainPresetRefused(
            f"{entry}: preset {p.name!r} is not served by this model: {error}",
            code="preset_variant_not_loaded",
            entry=entry,
        )
        record_refusal(exc)
        raise exc from error
    return int(p.dataset_id)
