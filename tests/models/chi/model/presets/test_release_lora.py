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
"""Checkpoint contract step 4a: LoRA variants, folded into the served weights for their preset (``ChiModel.select_preset``)."""

from __future__ import annotations

import json

import pytest
import torch

from nvalchemi_models.models.chi._layers.lora import (
    LoRAConfig,
    apply_lora,
    fold_adapters,
    lora_state_dict,
    merge_lora,
)
from nvalchemi_models.models.chi._presets import (
    PresetError,
    ReleaseFormatError,
    check_loaded_variant,
    group_hashes,
    model_identity,
    resolve_preset,
    validate_release_config,
)
from tests.models.chi.conftest import make_tiny_atomistics, set_seed

RANK, ALPHA = 2, 4.0
LORA = {"rank": RANK, "alpha": ALPHA, "targets": ["q_proj", "o_proj", "gate_proj"]}


def _slot(tag: str, dss: list[str]) -> dict:
    return {
        "energy_task": f"{tag}_energy",
        "forces_task": f"{tag}_forces",
        "datasets": list(dss),
        "energy_normalizer": {"transform": "linear", "default_dataset": dss[0],
                              "dataset_stats": {d: {"mean": 0.0, "std": 1.0} for d in dss}},
    }  # fmt: skip


def _model():
    """Slot ``old`` owns ds_a (base) and ds_r (the riding LoRA variant's); slot ``new`` owns ds_b (a LoRA + own-slot variant)."""
    set_seed(0)
    heads = {
        "grad_stack": {
            "kind": "stacked_gradient_energy_force",
            "slots": [_slot("old", ["ds_a", "ds_r"]), _slot("new", ["ds_b"])],
        }
    }
    return make_tiny_atomistics(
        heads=heads, direct_forces=False, dataset_list=["ds_a", "ds_b", "ds_r"], head_init_std=0.2,
        dataset_embedding_groups={"ds_a": "g", "ds_r": "g", "ds_b": "h"},
    )  # fmt: skip


def _state(model) -> dict:
    return {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}


def _adapters(model, seed: int) -> dict:
    """A trained-looking adapter (B != 0) and the offline-merged state dict of the same model (``merge_lora``, CPU)."""
    clone = _model()
    clone.load_state_dict(model.state_dict())
    apply_lora(clone, LoRAConfig(rank=RANK, alpha=ALPHA, targets=tuple(LORA["targets"])), seed=seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in (p for n, p in clone.named_parameters() if n.endswith(".B")):
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    ad = lora_state_dict(clone)
    merge_lora(clone)
    return ad, _state(clone)


def _cfg(model, *, rider: bool = True, slot_variant: bool = True) -> dict:
    cfg = json.loads(json.dumps(model.config.to_dict(), default=str))
    cfg.update(format_version=2, model_type="chi", **model_identity("chi-0-1k-cons"))
    cfg.pop("architectures", None)
    common = {"domain": "periodic", "charge_spin": False, "theory": "pbe", "dispersion": "none"}
    cfg["variants"], cfg["presets"] = (
        {},
        {
            "base_p": {
                "slot": "old",
                "datasets": ["ds_a"],
                "embedding_group": "g",
                "variant": None,
                **common,
            }
        },
    )
    if rider:
        cfg["variants"]["v_ride"] = {"lora": dict(LORA), "owns_slot": False, "slot": "old", "datasets": ["ds_r"], "embedding_group": "g",
                                     "sha256": None, "trained": "", "eval": ""}  # fmt: skip
        cfg["presets"]["ride_p"] = {
            "slot": "old",
            "datasets": ["ds_r"],
            "embedding_group": "g",
            "variant": "v_ride",
            **common,
        }
    if slot_variant:
        cfg["variants"]["v_slot"] = {"lora": dict(LORA), "slot": "new", "datasets": ["ds_b"], "embedding_group": "h",
                                     "sha256": None, "trained": "", "eval": ""}  # fmt: skip
        cfg["presets"]["slot_p"] = {
            "slot": "new",
            "datasets": ["ds_b"],
            "embedding_group": "h",
            "variant": "v_slot",
            **common,
        }
    return cfg


def _chi_model(model, cfg: dict, ads: dict):
    """``model``'s weights in a ``ChiModel`` whose construction carries ``cfg``'s variants / presets, with the LoRA adapters ``ads``
    (``{variant: {<module path>.lora_A / _B: tensor}}``, the release-file layout) in its adapter store."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.models.chi.checkpoint import ChiServing

    native = ChiModel(
        ChiSettings.from_dict(cfg).construction,
        serving=ChiServing(high_precision=True),
        device="cpu",
    )
    native.potential.load_state_dict(model.state_dict())
    with torch.no_grad():
        for name, ad in ads.items():
            holder = getattr(native.variants, name)
            for k, v in ad.items():
                holder.get_buffer(k.replace(".", "/")).copy_(v)
    return native


def _served(native, preset: str | None):
    """``(release_variant, state)`` of the module ``native`` serves for ``preset`` (``None``: the construction's default)."""
    if preset is not None:
        native.select_preset(preset)
    m = native._served_model(
        reference=False
    )  # the module the kernel path packs (the potential, or the preset's LoRA-folded copy)
    return m.release_variant, {k: v.detach() for k, v in m.state_dict().items()}


# ------------------------------------------------------------------------------------------------ the fold


def test_fold_adapters_equals_the_offline_merge_bitwise():
    model = _model()
    ad, merged = _adapters(model, seed=1)
    state = _state(model)
    keys = fold_adapters(state, ad, rank=RANK, alpha=ALPHA)
    assert keys and all(k.endswith(".weight") for k in keys)
    for k in merged:
        assert torch.equal(state[k], merged[k]), k
    assert any(
        not torch.equal(state[k], _state(model)[k]) for k in keys
    )  # the negative control: the fold changed weights


def test_fold_adapters_refusals():
    model = _model()
    ad, _ = _adapters(model, seed=1)
    one = next(k for k in ad if k.endswith("lora_A"))
    with pytest.raises(KeyError, match="pairs"):
        fold_adapters(_state(model), {one: ad[one]}, rank=RANK, alpha=ALPHA)
    with pytest.raises(ValueError, match="do not fit"):
        fold_adapters(_state(model), ad, rank=RANK + 1, alpha=ALPHA)
    with pytest.raises(KeyError, match="no weight"):
        fold_adapters(_state(model), {"model.nope.lora_A": ad[one], "model.nope.lora_B": ad[one.replace("lora_A", "lora_B")]},
                      rank=RANK, alpha=ALPHA)  # fmt: skip


# ------------------------------------------------------------------------------------------------ the contract


def test_riding_variant_validates_and_owns_no_slot_rows():
    model = _model()
    cfg = _cfg(model)
    assert validate_release_config(cfg) == 2
    state = _state(model)
    ad, _ = _adapters(model, seed=2)
    state.update({f"variants.v_ride.{k}": v for k, v in ad.items()})
    h0 = group_hashes(state, cfg)
    key = next(k for k in state if k.endswith("gate_W"))
    # slot old's rows (slot 0) are the BASE's: changing them moves sha256.base, not the rider's hash
    t = dict(state)
    t[key] = state[key].clone()
    t[key][0].view(-1)[0] += 1.0
    h1 = group_hashes(t, cfg)
    assert (
        h1["sha256.base"] != h0["sha256.base"]
        and h1["sha256.variant.v_ride"] == h0["sha256.variant.v_ride"]
    )
    # the rider's adapter and its (slot, dataset) cell move only its own hash
    t = dict(state)
    a = next(k for k in t if k.startswith("variants.v_ride.") and k.endswith("lora_B"))
    t[a] = state[a] + 1.0
    h2 = group_hashes(t, cfg)
    assert (
        h2["sha256.base"] == h0["sha256.base"]
        and h2["sha256.variant.v_ride"] != h0["sha256.variant.v_ride"]
    )
    refs = next(
        k for k in state if k.rsplit(".", 1)[-1] in ("refs_table", "mean_table", "rmsd_table")
    )
    t = dict(state)
    t[refs] = state[refs].clone()
    t[refs][0, 2] += 1.0  # (slot old, ds_r): sorted datasets ds_a 0, ds_b 1, ds_r 2
    h3 = group_hashes(t, cfg)
    assert (
        h3["sha256.base"] == h0["sha256.base"]
        and h3["sha256.variant.v_ride"] != h0["sha256.variant.v_ride"]
    )


def test_riding_refusals():
    model = _model()
    cfg = _cfg(model)
    cfg["variants"]["v_ride"]["lora"] = None
    with pytest.raises(ReleaseFormatError, match="only a LoRA variant may ride"):
        validate_release_config(cfg)
    cfg = _cfg(model)
    cfg["variants"]["v_ride"]["slot"] = "new"
    cfg["variants"]["v_ride"]["datasets"] = ["ds_b"]
    cfg["presets"].pop("ride_p")
    cfg["presets"]["r2"] = {**cfg["presets"]["base_p"], "slot": "old", "datasets": ["ds_r"]}
    with pytest.raises(ReleaseFormatError, match="which another variant owns"):
        validate_release_config(cfg)
    cfg = _cfg(model)
    cfg["variants"]["v_ride"]["owns_slot"] = "no"
    with pytest.raises(ReleaseFormatError, match="owns_slot must be"):
        validate_release_config(cfg)


# ------------------------------------------------------------------------------------------------ merge at load


def test_load_folds_only_the_selected_lora_variant():
    model = _model()
    ad_r, merged_r = _adapters(model, seed=3)
    ad_s, merged_s = _adapters(model, seed=4)
    native = _chi_model(model, _cfg(model), {"v_ride": ad_r, "v_slot": ad_s})
    variant, got = _served(native, None)
    assert variant is None
    want = _state(model)
    assert all(
        torch.equal(got[k], want[k]) for k in want
    )  # the base presets: the stored weights, bitwise
    for preset, variant, merged in (
        ("ride_p", "v_ride", merged_r),
        ("SLOT_P", "v_slot", merged_s),
        ("ds_r", "v_ride", merged_r),
    ):
        served, got = _served(native, preset)
        assert served == variant
        assert all(torch.equal(got[k], merged[k]) for k in merged), (
            preset
        )  # == the offline merge, bitwise
    served, got = _served(native, "base_p")
    assert served is None and all(torch.equal(got[k], want[k]) for k in want)
    with pytest.raises(PresetError, match="unknown preset"):
        native.select_preset("nope")
    assert sorted(native.variants.names()) == ["v_ride", "v_slot"]


def test_check_loaded_variant_refusals():
    model = _model()
    cfg = _cfg(model)
    ride, base, slot = (resolve_preset(cfg, n) for n in ("ride_p", "base_p", "slot_p"))
    assert ride.exclusive and slot.exclusive and not base.exclusive
    check_loaded_variant(cfg, None, base)  # the negative controls
    check_loaded_variant(cfg, "v_ride", ride)
    check_loaded_variant(cfg, "v_ride", None, dataset="ds_r")
    check_loaded_variant(cfg, None, None, dataset="ds_a")
    with pytest.raises(PresetError, match="load the file with preset='ride_p'"):
        check_loaded_variant(cfg, None, ride)
    with pytest.raises(PresetError, match="loaded for the exclusive preset"):
        check_loaded_variant(cfg, "v_ride", base)
    with pytest.raises(PresetError, match="loaded for the exclusive preset"):
        check_loaded_variant(cfg, "v_ride", slot)
    with pytest.raises(PresetError, match="is not one of them"):
        check_loaded_variant(cfg, "v_ride", None, dataset="ds_a")


# ------------------------------------------------------------------------------------------------ a REPLACING LoRA variant


def _cfg_replace(model) -> dict:
    """The base preset ``base_p`` (slot old, ds_a) plus the replacing variant ``omol_hfix_lora`` (adapter on ds_a, no rows) with its
    preset ``omol_hfix`` re-serving ds_a."""
    cfg = _cfg(model, rider=False, slot_variant=False)
    cfg["variants"]["omol_hfix_lora"] = {"lora": dict(LORA), "owns_slot": False, "slot": "old", "datasets": [],
                                         "embedding_group": None, "sha256": None, "trained": "", "eval": ""}  # fmt: skip
    cfg["presets"]["omol_hfix"] = {**cfg["presets"]["base_p"], "variant": "omol_hfix_lora"}
    # ds_r / ds_b stay served by base presets so every dataset is in one
    cfg["presets"]["rest_r"] = {**cfg["presets"]["base_p"], "datasets": ["ds_r"]}
    cfg["presets"]["rest_b"] = {
        **cfg["presets"]["base_p"],
        "slot": "new",
        "datasets": ["ds_b"],
        "embedding_group": "h",
    }
    return cfg


def test_replacing_variant_validates_and_is_identified_by_its_fields():
    from nvalchemi_models.models.chi._presets import variant_replaces

    cfg = _cfg_replace(_model())
    assert validate_release_config(cfg) == 2
    spec = cfg["variants"]["omol_hfix_lora"]
    assert variant_replaces(spec) and not variant_replaces({**spec, "datasets": ["ds_r"]})
    assert not variant_replaces({**spec, "owns_slot": True}) and not variant_replaces(
        {**spec, "lora": None}
    )


def test_replacing_preset_refusals():
    model = _model()
    cfg = _cfg_replace(model)
    cfg["presets"]["omol_hfix"]["datasets"] = ["ds_b"]  # another slot's dataset
    with pytest.raises(ReleaseFormatError, match="belongs to slot"):
        validate_release_config(cfg)
    cfg = _cfg_replace(model)
    cfg["presets"]["omol_hfix"]["datasets"] = ["ds_r"]
    cfg["presets"].pop("rest_r")  # a dataset of its slot that NO base preset serves
    with pytest.raises(ReleaseFormatError, match="no base preset|in no preset"):
        validate_release_config(cfg)
    cfg = _cfg_replace(model)
    cfg["presets"]["omol_hfix"]["datasets"] = []
    with pytest.raises(ReleaseFormatError, match="at least one dataset"):
        validate_release_config(cfg)
    cfg = _cfg_replace(model)
    cfg["presets"]["omol_hfix"]["datasets"] = [
        "ds_r"
    ]  # served by a base preset: the unserved check passes (negative control)
    assert validate_release_config(cfg) == 2
    cfg["presets"].pop("rest_r")
    cfg["presets"]["omol_hfix"]["datasets"] = ["ds_a", "ds_r"]
    with pytest.raises(ReleaseFormatError, match="no base preset"):
        validate_release_config(cfg)


def test_names_resolve_to_the_base_preset_unless_the_preset_name_is_exact():
    from nvalchemi_models.models.chi._presets import preset_variant

    cfg = _cfg_replace(_model())
    assert preset_variant(cfg, "ds_a") is None and preset_variant(cfg, "DS_A") is None
    assert preset_variant(cfg, "base_p") is None
    assert preset_variant(cfg, "omol_hfix") == "omol_hfix_lora"
    assert (
        resolve_preset(cfg, "ds_a").name == "base_p" and not resolve_preset(cfg, "ds_a").exclusive
    )
    p = resolve_preset(cfg, "OMOL_HFIX")
    assert (
        p.name == "omol_hfix"
        and p.exclusive
        and p.variant == "omol_hfix_lora"
        and p.datasets == ("ds_a",)
    )


def test_replacing_variant_round_trip_and_exclusivity():
    """The folded model equals the offline merge BITWISE: the fold is ``fold_adapters`` (the op order of ``merge_lora``) on the stored
    fp32 weights, the same rounding as the offline merge. Without a preset the base serves untouched."""
    model = _model()
    ad, merged = _adapters(model, seed=6)
    cfg = _cfg_replace(model)
    native = _chi_model(model, cfg, {"omol_hfix_lora": ad})
    assert native.variants.names() == ["omol_hfix_lora"]
    variant, got = _served(native, None)
    assert variant is None
    want = _state(model)
    assert all(torch.equal(got[k], want[k]) for k in want)
    variant, got = _served(native, "omol_hfix")
    assert variant == "omol_hfix_lora"
    assert all(torch.equal(got[k], merged[k]) for k in merged)
    assert any(
        not torch.equal(got[k], want[k]) for k in want
    )  # the negative control: the fold changed weights
    # a dataset name serves the BASE preset (no fold)
    variant, got = _served(native, "ds_a")
    assert variant is None and all(torch.equal(got[k], want[k]) for k in want)
    # exclusivity: the folded variant refuses the base preset and datasets outside its preset
    for other in ("base_p", "rest_b", "ds_a"):
        with pytest.raises(PresetError, match="loaded for the exclusive preset"):
            check_loaded_variant(cfg, "omol_hfix_lora", resolve_preset(cfg, other))
    with pytest.raises(PresetError, match="load the file with preset"):
        check_loaded_variant(cfg, None, resolve_preset(cfg, "omol_hfix"))
    check_loaded_variant(cfg, "omol_hfix_lora", None, dataset="ds_a")
    with pytest.raises(PresetError, match="is not one of them"):
        check_loaded_variant(cfg, "omol_hfix_lora", None, dataset="ds_b")


def test_replacing_and_riding_variants_on_one_slot():
    """A replacing variant next to a riding one on the same slot: the riding variant's dataset names still resolve to its preset, and
    the riding preset counts as a BASE preset in the one-preset-per-dataset rule (it is not replacing)."""
    from nvalchemi_models.models.chi._presets import preset_variant

    model = _model()
    cfg = _cfg_replace(model)
    ride = _cfg(model, slot_variant=False)
    cfg["variants"]["v_ride"], cfg["presets"]["ride_p"] = (
        ride["variants"]["v_ride"],
        ride["presets"]["ride_p"],
    )
    cfg["presets"].pop("rest_r")  # ds_r is served by the riding preset only
    assert validate_release_config(cfg) == 2
    assert preset_variant(cfg, "ds_r") == "v_ride" and resolve_preset(cfg, "ds_r").name == "ride_p"
    assert preset_variant(cfg, "ds_a") is None and resolve_preset(cfg, "ds_a").name == "base_p"
    assert preset_variant(cfg, "omol_hfix") == "omol_hfix_lora"
    # the riding preset is a base preset: a second base preset on ds_r clashes with it
    cfg["presets"]["rest_r"] = {**cfg["presets"]["base_p"], "datasets": ["ds_r"]}
    with pytest.raises(ReleaseFormatError, match="is in presets"):
        validate_release_config(cfg)


# ------------------------------------------------------------------------------------------------ split ranks

SPLIT = LoRAConfig(
    rank=RANK, alpha=ALPHA, targets=tuple(LORA["targets"]), per_target=(("gate_proj", 1, 3.0),)
)


def _split_adapters(model, seed: int):
    clone = _model()
    clone.load_state_dict(model.state_dict())
    apply_lora(clone, SPLIT, seed=seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in (p for n, p in clone.named_parameters() if n.endswith(".B")):
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    ad = lora_state_dict(clone)
    merge_lora(clone)
    return ad, _state(clone)


def test_split_rank_fold_equals_the_offline_merge_and_widths():
    model = _model()
    ad, merged = _split_adapters(model, seed=5)
    gate = [k for k in ad if ".gate_proj.lora_A" in k]
    assert gate and all(ad[k].shape[0] == 1 for k in gate)  # the per-target rank
    assert all(
        ad[k].shape[0] == RANK for k in ad if k.endswith(".lora_A") and ".gate_proj." not in k
    )
    state = _state(model)
    fold_adapters(state, ad, rank=RANK, alpha=ALPHA, per_target=SPLIT.spec()["per_target"])
    for k in merged:
        assert torch.equal(state[k], merged[k]), k  # gate's own alpha / r scale (3.0 / 1), bitwise
    with pytest.raises(
        ValueError, match="do not fit"
    ):  # the split adapter does not fold at the single rank
        fold_adapters(_state(model), ad, rank=RANK, alpha=ALPHA)


def test_split_rank_release_round_trip_bitwise():
    model = _model()
    ad, merged = _split_adapters(model, seed=6)
    ad_r, _ = _adapters(
        model, seed=7
    )  # the rider keeps a single-rank adapter: both specs in one model
    cfg = _cfg(model)
    cfg["variants"]["v_slot"]["lora"] = SPLIT.spec()
    native = _chi_model(model, cfg, {"v_slot": ad, "v_ride": ad_r})
    _, base = _served(native, None)
    want = _state(model)
    assert all(torch.equal(base[k], want[k]) for k in want)  # base outside the adapter: bitwise
    _, got = _served(native, "slot_p")
    assert all(torch.equal(got[k], merged[k]) for k in merged)
    assert native.potential.config.variants["v_slot"]["lora"]["per_target"] == {
        "gate_proj": {"rank": 1, "alpha": 3.0}
    }


def test_split_rank_config_validation():
    from nvalchemi_models.models.chi._layers.lora import parse_per_target

    c = LoRAConfig.from_cfg({"rank": 64, "alpha": 128, "targets": ["q_proj", "gate_proj"],
                             "per_target": {"gate_proj": {"rank": 16, "alpha": 32}}})  # fmt: skip
    assert c.rank_alpha("gate_proj") == (16, 32.0) and c.rank_alpha("q_proj") == (64, 128.0)
    with pytest.raises(ValueError, match="both rank and alpha"):
        parse_per_target({"gate_proj": {"rank": 16}})
    with pytest.raises(ValueError, match="not in lora.targets"):
        LoRAConfig(rank=4, alpha=8, targets=("q_proj",), per_target=(("gate_proj", 2, 4.0),))
    assert (
        "per_target" not in LoRAConfig(rank=4, alpha=8, targets=("q_proj",)).spec()
    )  # single-rank specs unchanged


def test_two_stage_combine_equals_stage2_merge_bitwise():
    from nvalchemi_models.models.chi._layers.lora import combine_stage_adapters

    teacher = _model()
    t_state = _state(teacher)
    s1 = LoRAConfig(rank=RANK, alpha=ALPHA, targets=("q_proj", "o_proj"))
    m1 = _model()
    m1.load_state_dict(teacher.state_dict())
    apply_lora(m1, s1, seed=8)
    g = torch.Generator().manual_seed(8)
    with torch.no_grad():
        for p in (p for n, p in m1.named_parameters() if n.endswith(".B")):
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    ad1 = lora_state_dict(m1)
    merge_lora(m1)
    base2 = _state(m1)
    s2 = LoRAConfig(rank=1, alpha=3.0, targets=("gate_proj",))
    m2 = _model()
    m2.load_state_dict(base2)
    apply_lora(m2, s2, seed=9)
    with torch.no_grad():
        for p in (p for n, p in m2.named_parameters() if n.endswith(".B")):
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    ad2 = lora_state_dict(m2)
    merge_lora(m2)
    merged2 = _state(m2)
    state, ads, spec = combine_stage_adapters(t_state, (s1.spec(), ad1), base2, (s2.spec(), ad2))
    assert spec["per_target"] == {"gate_proj": {"rank": 1, "alpha": 3.0}} and spec["rank"] == RANK
    assert all(
        torch.equal(
            state[f"{m.rsplit('.lora_', 1)[0]}.weight"],
            t_state[f"{m.rsplit('.lora_', 1)[0]}.weight"],
        )
        for m in ad1
    )
    fold_adapters(state, ads, rank=spec["rank"], alpha=spec["alpha"], per_target=spec["per_target"])
    assert all(torch.equal(state[k], merged2[k]) for k in merged2)
    with pytest.raises(ValueError, match="not teacher \\+ stage 1 merged"):
        combine_stage_adapters(
            t_state, (s1.spec(), ad1), t_state, (s2.spec(), ad2)
        )  # stage 2 trained on the wrong base


def test_domain_dataset_id_follows_the_chi_models_loaded_variant():
    """``dataset_id_of_preset`` / ``serving_module`` for a ``ChiModel``: a LoRA preset is served from the folded copy of the preset the model was loaded for; the
    bare base potential is still refused."""
    from nvalchemi_models.models.chi._backends.cute.domain_decomposition.preset import (
        serving_module,
    )
    from nvalchemi_models.models.chi.domain_decomposition import (
        DomainPresetRefused,
        dataset_id_of_preset,
    )

    model = _model()
    ad_s, merged_s = _adapters(model, seed=4)
    native = _chi_model(model, _cfg(model, rider=False), {"v_slot": ad_s})
    with pytest.raises(DomainPresetRefused) as err:  # the documented handle for the base weights
        dataset_id_of_preset(native.potential, "slot_p")
    assert err.value.code == "preset_variant_not_loaded"
    native.select_preset("slot_p")
    assert dataset_id_of_preset(native, "slot_p") == 1  # ds_b: sorted(ds_a, ds_b, ds_r)
    module = serving_module(native)
    assert module.release_variant == "v_slot" and all(
        torch.equal(module.state_dict()[k], merged_s[k]) for k in merged_s
    )
    with pytest.raises(DomainPresetRefused):  # a model loaded for a variant serves only its presets
        dataset_id_of_preset(native, "base_p")
    native.select_preset("base_p")
    assert (
        dataset_id_of_preset(native, "base_p") == 0 and serving_module(native) is native.potential
    )
    with pytest.raises(
        DomainPresetRefused
    ):  # loaded for the base: the variant preset needs select_preset first
        dataset_id_of_preset(native, "slot_p")
