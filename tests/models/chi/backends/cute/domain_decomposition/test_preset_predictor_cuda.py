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
"""``load_domain_predictor(..., preset=NAME)`` on a GPU: the predictor resolves the dataset id by name (``predictor.dataset_id``) and serves the same function as a
predictor loaded without a preset, refuses a call for another dataset, and refuses a LoRA-variant preset before it loads anything."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (
    DomainPresetRefused,
)
from nvalchemi_models.models.chi.domain_decomposition import load_domain_predictor
from tests.models.chi import _v3_builders as vb
from tests.models.chi.backends.cute.domain_decomposition._cuda_pipelines import (
    HEADS,
    LAYERS,
    N,
    _heads,
    crystal_atoms,
    crystal_system,
    model_widths,
    needs_gpus,
    run_cuda_ranks,
)

pytestmark = [pytest.mark.cuda, needs_gpus(1)]

PRESETS = {
    "efs": {
        "slot": "energy", "datasets": ["test_ds"], "domain": "periodic", "charge_spin": False, "variant": None,
        "embedding_group": None, "dispersion": "none", "theory": "pbe",
    },
    "efs_lora": {
        "slot": "energy", "datasets": ["test_ds"], "domain": "periodic", "charge_spin": False, "variant": "v_lora",
        "embedding_group": None, "dispersion": "none", "theory": "pbe",
    },
}  # fmt: skip
VARIANTS = {"v_lora": {"lora": {"rank": 2, "alpha": 4, "targets": ["q_proj"]}}}


def _model(gradient: bool, device):
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings

    hidden, intermediate = model_widths(device)
    args = vb.builder_args(
        hidden=hidden, intermediate=intermediate, layers=LAYERS, num_heads=HEADS, n_atoms=N, n_padded=N,
        mode="crystal", grad_force=gradient,
    )  # fmt: skip
    cfg = ChiSettings(
        **{
            **vb.base_cfg(), **vb.v3_cfg(args), **vb.SHIPPED_EMBED_DIMS,
            "direct_forces": not gradient, "heads": _heads(gradient),
        }
    )  # fmt: skip
    torch.manual_seed(0)
    model = ChiForAtomisticsBase(cfg).to(device).eval()
    model.requires_grad_(False)
    model.config._replace_construction_in_place(variants=VARIANTS, presets=PRESETS)
    return model


def _body(rank, world, *, gradient):
    dev = torch.device("cuda", rank)
    pos, cell, z = crystal_system(
        crystal_atoms(world, gradient=gradient, precision="high_precision")
    )
    pbc = torch.ones(3, dtype=torch.bool, device=dev)
    ds = torch.zeros(1, dtype=torch.int64, device=dev)
    args = (pos.to(dev), z.to(dev), int(pos.shape[0]), cell.to(dev), pbc, ds)
    named = load_domain_predictor(_model(gradient, dev), True, dev, preset="efs", cuda_graph=False)
    plain = load_domain_predictor(_model(gradient, dev), True, dev, cuda_graph=False)
    a = named.predict(*args, want_stress=True)
    b = plain.predict(*args, want_stress=True)
    row = {
        "dataset_id": named.dataset_id, "plain_dataset_id": plain.dataset_id,
        "e": (float(a.energy), float(b.energy)),
        "f": float((a.forces - b.forces).abs().max() / b.forces.abs().max()),
        "s": float((a.stress - b.stress).abs().max() / b.stress.abs().max()),
    }  # fmt: skip
    try:
        named.predict(*args[:-1], torch.ones(1, dtype=torch.int64, device=dev))
    except DomainPresetRefused as exc:
        row["mismatch"] = exc.code
    try:
        load_domain_predictor(_model(gradient, dev), True, dev, preset="efs_lora", cuda_graph=False)
    except DomainPresetRefused as exc:
        row["lora"] = exc.code
    return row


@pytest.mark.parametrize("gradient", [False, True], ids=["direct", "gradient"])
def test_the_predictor_loaded_for_a_preset_serves_its_dataset(gradient):
    row = run_cuda_ranks(_body, 1, gradient=gradient)[0]
    assert row["dataset_id"] == 0 and row["plain_dataset_id"] is None
    # the same function: the energy is identical, the gradient backward's summation order moves the forces / stress by fp32 rounding
    assert row["e"][0] == row["e"][1] and row["f"] < 1e-5 and row["s"] < 1e-5
    assert row["mismatch"] == "preset_dataset_mismatch"
    assert row["lora"] == "preset_variant_not_loaded"
