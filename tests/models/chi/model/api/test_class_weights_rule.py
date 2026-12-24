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

"""The canonical-weights rule (``OptimizedOptions.canonical_weights``), on CPU: ``class`` (the default, for any model) rounds the decoder-linear
weights to bf16 in place, silently; ``stored`` keeps them and, when they are not bf16 values, warns ONCE (``ClassWeightsWarning``) that canonical
and optimized execution compute different functions. The shipped checkpoints store fp32 masters, and a LoRA preset is served as the bf16
rounding of (master + adapter), folded in fp32 first."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest
import torch

from nvalchemi_models.models.chi._serving.class_weights import (
    ClassWeightsWarning,
    _class_weights,
    class_rounding_change,
)
from nvalchemi_models.models.chi._serving.loader import _prepare_model
from nvalchemi_models.models.chi._serving.runtime import OptimizedOptions
from tests.models.chi._systems import builder_args
from tests.models.chi._v3_builders import build_model

# CHI_NATIVES: a directory of converted native checkpoints (<name>/model.safetensors); the natives test is skipped without it
NATIVES = Path(os.environ["CHI_NATIVES"]) if os.environ.get("CHI_NATIVES") else None


def _model():
    args = builder_args(
        n_atoms=8, mode="molecule", hidden=64, intermediate=128, layers=2, grad_force=False
    )
    args.init_params = True
    return build_model(args)


def _weights(model) -> list[torch.Tensor]:
    return [w.detach().clone() for _, w in _class_weights(model)]


def _bitwise_equal(before: list[torch.Tensor], after: list[torch.Tensor]) -> bool:
    return len(before) == len(after) and all(
        a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        for a, b in zip(before, after)
    )


def _load_silently(model, options: OptimizedOptions) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", ClassWeightsWarning)
        _prepare_model(model, options)


def test_default_class_replaces_the_weights_in_place_silently_and_is_idempotent():
    model = _model()
    changed, worst = class_rounding_change(model)
    assert (
        changed > 0 and 0 < worst < 2**-8
    )  # random fp32 weights; bf16 rounding is at most half an ulp
    _load_silently(model, OptimizedOptions())  # the rounding is the defined semantics: no warning
    # the caller's model now holds bf16 values: canonical execution computes what the optimized pack does
    assert class_rounding_change(model) == (0, 0.0)
    once = _weights(model)
    _load_silently(model, OptimizedOptions())  # a second load: no warning
    assert _bitwise_equal(once, _weights(model))  # and no change


def test_stored_leaves_the_weights_bitwise_untouched_and_says_the_functions_differ():
    model = _model()
    before = _weights(model)
    with pytest.warns(ClassWeightsWarning, match="different functions"):
        _prepare_model(model, OptimizedOptions(canonical_weights="stored"))
    assert _bitwise_equal(before, _weights(model))


def test_representable_weights_load_silently_and_unchanged():
    model = _model()
    with torch.no_grad():
        for _, w in _class_weights(model):
            w.copy_(w.to(torch.bfloat16).to(w.dtype))
    before = _weights(model)
    _load_silently(model, OptimizedOptions())
    assert _bitwise_equal(before, _weights(model))


def _lora_scale(lora: dict, module_path: str) -> float:
    per = dict(lora.get("per_target") or {})
    t = per.get(module_path.rsplit(".", 1)[-1])
    rank, alpha = (t["rank"], t["alpha"]) if t else (lora["rank"], lora["alpha"])
    return float(alpha) / int(rank)


def _fold_then_round(path: Path, variant: str | None, lora: dict | None) -> dict[str, torch.Tensor]:
    """The served decoder weights computed from the FILE, independently of the package: ``bf16(master + (B @ A) * scale)`` (fold in fp32 on
    the CPU, then round), or ``bf16(master)`` for a base preset. Keyed by the potential's parameter name."""
    from safetensors import safe_open

    out = {}
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        for k in keys:
            if not k.startswith("potential."):
                continue
            out[k[len("potential.") :]] = f.get_tensor(k)
        if variant is not None:
            # the file's adapter keys: variants.<variant>.<module/path>/lora_A (a buffer name holds no dot)
            pre, folded = f"variants.{variant}.", 0
            for k in sorted(keys):
                if k.startswith(pre) and k.endswith("/lora_A"):
                    mod = k[len(pre) : -len("/lora_A")].replace("/", ".")
                    a = f.get_tensor(k).float()
                    b = f.get_tensor(k[: -len("lora_A")] + "lora_B").float()
                    w = out[mod + ".weight"]
                    out[mod + ".weight"] = w + ((b @ a) * _lora_scale(lora, mod)).to(w.dtype)
                    folded += 1
            assert folded, f"{path}: no adapter pairs under {pre!r}"
    return {k: v.to(torch.bfloat16).to(v.dtype) for k, v in out.items() if v.dtype == torch.float32}


@pytest.mark.skipif(
    NATIVES is None, reason="CHI_NATIVES (a directory of converted native checkpoints) is not set"
)
def test_shipped_natives_store_masters_and_serve_fold_then_round_weights():
    """Per shipped model: its decoder-linear weights are fp32 MASTERS, not bf16 values (the trained parameters: rounding them in the file
    would change every LoRA preset), and canonical execution serves, for the base preset and for an adapter preset, exactly the bf16
    rounding of (master + adapter) folded in fp32 first, computed here from the file (CPU, bitwise)."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi._presets import _cfg, presets_of, resolve_preset

    found = sorted(p.parent for p in NATIVES.glob("*/model.safetensors"))
    assert found, f"no <name>/model.safetensors under {NATIVES}"
    bad = []
    for ckpt in found:  # every model is checked before the verdict
        path = ckpt / "model.safetensors"
        model = ChiModel.from_checkpoint(path, device="cpu")
        if class_rounding_change(model.potential)[0] == 0:
            bad.append(
                f"{ckpt.name}: decoder weights are all bf16 values (the fp32 masters are gone)"
            )
        cfg = model.potential.config
        names = list(presets_of(_cfg(cfg)))
        base = next((n for n in names if resolve_preset(cfg, n).variant is None), None)
        lora = [
            n for n in names if resolve_preset(cfg, n).exclusive and resolve_preset(cfg, n).variant
        ]
        adapter = "omol" if "omol" in lora else (lora[0] if lora else None)
        for preset in (base, adapter):
            if preset is None:
                continue
            m = ChiModel.from_checkpoint(path, device="cpu", preset=preset)
            variant = resolve_preset(cfg, preset).variant if preset == adapter else None
            want = _fold_then_round(
                path, variant, dict(m._config.variants or {})[variant]["lora"] if variant else None
            )
            served = m._reference_serving().runtime.model
            got = {n: w.detach() for n, w in _class_weights(served)}
            diff = [n for n, w in got.items() if not _bitwise_equal([want[n]], [w])]
            if diff or not got:
                bad.append(
                    f"{ckpt.name}/{preset}: {len(diff)} of {len(got)} served decoder weights differ, e.g. {diff[:3]}"
                )
            del m
        del model
    assert not bad, "; ".join(bad) + f"; checked {[c.name for c in found]}"
