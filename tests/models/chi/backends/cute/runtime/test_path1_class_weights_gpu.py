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

"""high-precision optimized execution vs canonical execution on crystals, inside the parity bar (it was 1.8 meV/atom on wbm-3-44264 before ``canonical_weights='class'``).

Needs trained weights: ``CHI_TEST_CHECKPOINT`` names a native Chi checkpoint (``ChiModel.from_checkpoint``), ``CHI_TEST_PRESET`` the
preset it serves (optional when the file names its serving preset)."""

from __future__ import annotations

import os

import pytest
import torch

from tests.models.chi._optimized import optimized

CKPT = os.environ.get("CHI_TEST_CHECKPOINT")
PRESET = os.environ.get("CHI_TEST_PRESET") or None
pytestmark = [
    pytest.mark.skipif(
        not CKPT, reason="needs CHI_TEST_CHECKPOINT (a trained native Chi checkpoint)"
    ),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
]


def _crystals() -> list[dict[str, torch.Tensor]]:
    """Rattled crystals near equilibrium (an FCC Cu block, a rattled simple-cubic Mg / O / Si lattice) as ``make_spec`` mappings."""
    from tests.models.chi._batches import stack_systems
    from tests.models.chi._release_fakes import chi_inputs
    from tests.models.chi._systems import builder_args, make_system

    out = []
    for kw in (
        {"structure": "fcc", "elements": "29", "n_atoms": 32},
        {"structure": "lattice", "elements": "8,12,14", "n_atoms": 27, "spacing": 2.1},
    ):
        args = builder_args(mode="crystal", seed=len(out), **kw)
        inp = chi_inputs(stack_systems([make_system(args, "cuda")]))
        inp.pop("dataset_index")  # the served preset's dataset
        out.append(inp)
    return out


def test_high_precision_optimized_vs_canonical_inside_the_bar():
    from nvalchemi_models.models.chi import ChiModel

    src = ChiModel.from_checkpoint(CKPT, device="cuda")
    rec, state = src.export_construction(), src.state_dict()
    serving = rec.serving.model_copy(update={"high_precision": True})
    fast, ref = (ChiModel(rec.model, serving=serving, device="cuda") for _ in range(2))
    for m in (fast, ref):
        m.load_state_dict(state)
        if PRESET is not None:
            m.select_preset(PRESET)
        m.eval()
    fast_exec, fast_snap = optimized(
        fast
    )  # optimized execution: the optimized execution of a snapshot; canonical execution: the plain call
    for i, inp in enumerate(_crystals()):
        n = int(inp["atomic_numbers"].numel())
        o2, o1 = fast_exec(inp), ref(inp)
        assert fast_snap.runtime.last_path == "release", (
            "optimized execution must run on the release kernels"
        )
        e2, e1 = float(o2["energy"].sum()) / n, float(o1["energy"].sum()) / n
        df = float((o2["forces"].double() - o1["forces"].double()).abs().max())
        assert abs(e2 - e1) * 1e3 <= 0.05, (i, (e2 - e1) * 1e3)
        assert df <= 1e-4, (i, df)
