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

"""Host facts of a loaded ``ChiForAtomisticsBase`` the canonical runtime reads (the one stacked head group, the precision key). An
optimized backend builds its ``ModelSpec`` / weight packs on top (``nvalchemi_models.models.chi._backends.cute.spec``).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "GRAD_KINDS",
    "HeadFacts",
    "MODEL_OUTSIDE_CONTRACT",
    "ModelOutsideContract",
    "precision_key",
]

GRAD_KINDS = ("stacked_gradient_energy_force", "stacked_gradient_energy_force_stress")


def precision_key(high_precision) -> str:
    """The internal route key of the numerics: ``"high_precision"`` for ``high_precision=True``, ``"default"`` otherwise. The route keys
    themselves (``"default"`` / ``"high_precision"``, or the internal ``PrecisionClass``) pass through."""
    v = getattr(high_precision, "value", high_precision)
    if isinstance(v, bool):
        return "high_precision" if v else "default"
    if v in ("default", "high_precision"):
        return v
    raise ValueError(f"high_precision must be a bool, got {high_precision!r}")


MODEL_OUTSIDE_CONTRACT = "model_outside_contract"


class ModelOutsideContract(ValueError):
    """The model is outside the release pipeline's contract (several head groups, no ``head_cutoff_caps``, a head ``down_scale`` the tables do
    not reproduce): a TYPED refusal with the stable ``code`` ``model_outside_contract``. ``load_release`` raises it as ``RuntimeRefused`` with
    that code; a ``ValueError`` (the model's configuration is the invalid value)."""

    code = MODEL_OUTSIDE_CONTRACT


@dataclass(frozen=True)
class HeadFacts:
    """Host facts of the one stacked head group.

    Attributes:
        name: Head group name in ``config.heads``.
        kind: Head kind (``stacked_direct_energy_force[_stress]`` / ``stacked_gradient_...``).
        slots: The ``slots`` spec entries (tasks per slot).
        dataset_names: ``sorted(dataset_list)``: the ``dataset_id`` namespace.
        dataset_to_slot: Owning slot of each dataset id.
        dense_dead: Per dataset id: the dense (last) head group is masked off for it.
    """

    name: str
    kind: str
    slots: tuple[dict, ...]
    dataset_names: tuple[str, ...]
    dataset_to_slot: tuple[int, ...]
    dense_dead: tuple[bool, ...]
    intermediate: int
    # the model's head slots this pipeline was built for (None = all): a preset's load-time slice (``load_release(preset=)``); ``slots`` /
    # ``dataset_to_slot`` are then in the sliced numbering and a dataset owned by a dropped slot maps to -1 (refused at plan time)
    kept_slots: tuple[int, ...] | None = None

    @property
    def gradient(self) -> bool:
        return self.kind in GRAD_KINDS

    @property
    def with_stress(self) -> bool:
        return self.kind.endswith("_stress")


def _head_group_name(model) -> str:
    names = list(model.config.heads)
    if len(names) != 1:
        raise ModelOutsideContract(
            f"the release pipeline handles ONE stacked head group, the model has {names}"
        )
    return names[0]


def _dense_dead(config, names: list[str]) -> tuple[bool, ...]:
    """Dataset ``d`` runs without the dense (last) head group iff its ``head_group_datasets`` entry excludes it
    (production: periodic datasets are ``(0,)`` and the dense 30 A group is masked; molecules use every group)."""
    groups = len(tuple(config.head_cutoff_caps or ()))
    hgd = dict(getattr(config, "head_group_datasets", None) or {})
    return tuple(bool(groups > 1 and d in hgd and (groups - 1) not in tuple(hgd[d])) for d in names)
