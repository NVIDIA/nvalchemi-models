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

"""Preset switching never double-rounds: an optimized base-preset call leaves the fp32 masters untouched (the caller's model, its
specialized snapshot, and a saved file), so a LoRA preset served after it is the same function as one loaded fresh: bf16(master + adapter),
folded in fp32 first. Needs a shipped native checkpoint (CHI_NATIVES; the smallest one is used) and a GPU."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from nvalchemi_models.models.chi._serving.class_weights import _class_weights

NATIVES = Path(os.environ["CHI_NATIVES"]) if os.environ.get("CHI_NATIVES") else None
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(
        NATIVES is None,
        reason="CHI_NATIVES (a directory of converted native checkpoints) is not set",
    ),
]


def _decoder(module) -> dict[str, torch.Tensor]:
    return {n: w.detach().float().cpu().clone() for n, w in _class_weights(module)}


def _differ(a: dict, b: dict) -> list[str]:
    assert set(a) == set(b)
    return [k for k in a if not torch.equal(a[k].view(torch.int32), b[k].view(torch.int32))]


def test_a_base_call_leaves_the_masters_and_a_later_adapter_preset_serves_the_fresh_weights(
    tmp_path,
):
    from nvalchemi_models.execution import prepare_execution
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi._presets import _cfg, presets_of, resolve_preset
    from nvalchemi_models.registry import load_model, save_model
    from tests.models.chi.model.inputs.test_native_model import _inputs

    path = min(NATIVES.glob("*/model.safetensors"), key=lambda p: p.stat().st_size)
    model = ChiModel.from_checkpoint(path, device="cuda")
    cfg = model.potential.config
    names = list(presets_of(_cfg(cfg)))
    base = next(n for n in names if resolve_preset(cfg, n).variant is None)
    lora = [n for n in names if resolve_preset(cfg, n).exclusive and resolve_preset(cfg, n).variant]
    assert lora, f"{path}: no LoRA preset to switch to"
    adapter = "omol" if "omol" in lora else lora[0]
    inp = {k: v.cuda() for k, v in _inputs(counts=(5, 6), periodic=(False, False), seed=3).items()}
    masters = _decoder(model.potential)

    model.select_preset(base)
    execution = prepare_execution(model, mode="optimized")
    execution(inp)
    snapshot = execution._call_model.model
    assert not _differ(masters, _decoder(model.potential)), (
        "the base call changed the caller's masters"
    )
    assert not _differ(masters, _decoder(snapshot.potential)), (
        "the base call rounded the snapshot's masters in place"
    )
    save_model(model, tmp_path / "saved.safetensors")
    assert not _differ(
        masters, _decoder(load_model(tmp_path / "saved.safetensors", device="cpu").potential)
    )

    model.select_preset(adapter)
    switched = prepare_execution(model, mode="optimized")
    e_switched = switched(inp)["energy"].double().cpu()
    fresh_model = ChiModel.from_checkpoint(path, device="cuda", preset=adapter)
    fresh = prepare_execution(fresh_model, mode="optimized")
    e_fresh = fresh(inp)["energy"].double().cpu()
    served_fresh = _decoder(fresh._call_model.model.__dict__["_served"])
    diff = _differ(served_fresh, _decoder(switched._call_model.model.__dict__["_served"]))
    assert not diff, (
        f"{adapter}: {len(diff)} served decoder weights differ from a fresh load, e.g. {diff[:3]}"
    )
    assert torch.equal(e_switched, e_fresh)  # the optimized energy is bitwise call to call
    snapshot.select_preset(adapter)  # the base call's snapshot switching itself
    diff = _differ(served_fresh, _decoder(snapshot._served_model(reference=False)))
    assert not diff, (
        f"{adapter}: the base snapshot serves {len(diff)} decoder weights unlike a fresh load"
    )
