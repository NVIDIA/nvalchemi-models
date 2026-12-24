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
"""Chi's prepared-input and output contract (:func:`make_spec`): a graph-free mapping (no neighbor lists) with direct energy / forces
(/ stress) outputs."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi.config import ChiConfig
from nvalchemi_models.specs import (
    ConditioningSpec,
    DirectOutput,
    ModelSpec,
    RepresentationSpec,
    TensorSpec,
)

__all__ = ("make_spec",)

_INDEX_KEYS = ("atomic_numbers", "batch_idx", "batch_ptr")
_SYSTEM_KEYS = ("charge", "spin", "dataset_index")


def _head_kind(model: ChiConfig) -> str:
    heads = dict(model.heads or {})
    if len(heads) != 1:
        raise ValueError(
            f"a Chi native model has ONE stacked head group, the construction has {sorted(heads)}"
        )
    return str(dict(next(iter(heads.values())))["kind"])


def _has_stress(model: ChiConfig) -> bool:
    return _head_kind(model).endswith("_stress")


def make_spec(config: ChiConfig) -> ModelSpec:
    """Chi's immutable prepared-input and output contract.

    Parameters
    ----------
    config : ChiConfig
        The model record (the datasets, the element range and whether the heads carry stress are read from it).

    Returns
    -------
    ModelSpec
        A graph-free mapping contract (no neighbor lists) with direct energy / forces (/ stress) outputs.
    """
    m = config
    names = sorted(set(m.dataset_list))
    caps = tuple(float(c) for c in (m.head_cutoff_caps or ()))
    representation = RepresentationSpec(
        name="ordinary",
        assumptions=(
            "graph-free: the image lists are built inside the model from positions and cell",
            f"smooth attention cutoffs {caps} Angstrom (head groups); a non-periodic axis takes a 300 Angstrom basis vector",
            "forces and stress are direct outputs of the release backward (no input adjoints)",
            "public spin is 2S and becomes spin multiplicity (2S + 1) once",
            f"dataset_index selects the per-dataset head in sorted(dataset_list) = {names}",
        ),
    )

    def idx(shape: str, quantity: str) -> TensorSpec:
        return TensorSpec(
            shape=shape,
            native_dtype=torch.int32,
            quantity=quantity,
            unit=None,
            convertible_dtypes=("int",),
        )

    def system(quantity: str, unit: str | None) -> TensorSpec:
        return TensorSpec(
            shape="[B]",
            native_dtype=torch.int32,
            quantity=quantity,
            unit=unit,
            convertible_shapes=("[B,1]",),
            convertible_dtypes=("int",),
        )

    tensors = {
        "atomic_numbers": idx("[N]", "atomic_number"),
        "batch_idx": idx("[N]", "system_index"),
        "batch_ptr": idx("[B+1]", "atom_offset"),
        "positions": TensorSpec(
            shape="[N,3]", native_dtype=torch.float32, quantity="positions", unit="Angstrom"
        ),
        "cell": TensorSpec(
            shape="[B,3,3]", native_dtype=torch.float32, quantity="cell", unit="Angstrom"
        ),
        "pbc": TensorSpec(shape="[B,3]", native_dtype=torch.bool, quantity="pbc", unit=None),
        "charge": system("total_charge", "e"),
        "spin": system("twice_spin", None),
        "dataset_index": system("dataset_index", None),
    }
    outputs: dict[str, DirectOutput] = {
        "energy": DirectOutput(
            tensor=TensorSpec(
                shape="[B,1]", native_dtype=torch.float64, quantity="energy", unit="eV"
            )
        ),
        "forces": DirectOutput(
            tensor=TensorSpec(
                shape="[N,3]", native_dtype=torch.float32, quantity="forces", unit="eV/Angstrom"
            )
        ),
    }
    if _has_stress(m):
        outputs["stress"] = DirectOutput(
            tensor=TensorSpec(
                shape="[B,3,3]", native_dtype=torch.float32, quantity="stress", unit="eV/Angstrom^3"
            )
        )
    return ModelSpec(
        representation=representation,
        neighbors=(),
        required_inputs=frozenset(
            {"atomic_numbers", "batch_idx", "batch_ptr", "positions", "cell", "pbc"}
        ),
        optional_inputs=frozenset(_SYSTEM_KEYS),
        tensors=tensors,
        conditioning={
            "charge": ConditioningSpec(
                meaning="total system charge in elementary-charge units",
                omission="model_default",
                domain="integer values",
            ),
            "spin": ConditioningSpec(
                meaning="public 2S value converted once to spin multiplicity",
                omission="model_default",
                domain="non-negative integer values (default 0: closed shell)",
            ),
            "dataset_index": ConditioningSpec(
                meaning="per-system dataset (head) index into sorted(dataset_list)",
                omission="model_default",
                domain=f"integer values in [0, {max(len(names) - 1, 0)}] (default: the serving preset's dataset, else 0)",
            ),
        },
        outputs=outputs,
    )
