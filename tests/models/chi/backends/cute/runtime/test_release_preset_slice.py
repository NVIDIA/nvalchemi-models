# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One head slot per preset: ``build_model_spec(model, keep_slots)`` builds the head facts of only the kept slots (``head_slots`` = len, ``dataset_to_slot`` renumbered, a dropped slot's datasets -> -1), ``_head_tables`` slices every slot-leading tensor to exactly those rows, and a runtime built that way refuses a dataset of a dropped slot (``slot_not_loaded``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import tests.models.chi._v3_builders as vb
from nvalchemi_models.models.chi._backends.cute import runtime as rt_mod
from nvalchemi_models.models.chi._backends.cute import spec as S


def _two_slot_heads() -> dict:
    def norm(ds: str, mean: float, std: float) -> dict:
        return {
            "transform": "linear",
            "default_dataset": ds,
            "dataset_stats": {ds: {"mean": mean, "std": std}},
        }

    def slot(tag: str, ds: str, me, se, sf) -> dict:
        return {"energy_task": f"{tag}_energy", "forces_task": f"{tag}_forces", "datasets": [ds],
                "energy_normalizer": norm(ds, me, se), "forces_normalizer": norm(ds, 0.0, sf)}  # fmt: skip

    return {"ef_stack": {"kind": "stacked_direct_energy_force",
                         "slots": [slot("a", "ds_a", 1.5, 2.0, 1.3), slot("b", "ds_b", -0.7, 0.5, 0.6)]}}  # fmt: skip


@pytest.fixture
def model(monkeypatch):
    R, why = S.kernel_package()
    if R is None:
        pytest.skip(why)
    base = vb.base_cfg
    monkeypatch.setattr(
        vb,
        "base_cfg",
        lambda: {**base(), "dataset_list": ["ds_a", "ds_b"], "num_datasets_for_embedding": 2},
    )
    monkeypatch.setattr(vb, "heads_spec", lambda grad_force=False: _two_slot_heads())
    v3 = vb.v3_cfg

    def v3_two(a):
        c = v3(a)
        if "head_group_datasets" in c:
            c["head_group_datasets"] = {
                d: g for d in ("ds_a", "ds_b") for g in c["head_group_datasets"].values()
            }
        return c

    monkeypatch.setattr(vb, "v3_cfg", v3_two)
    args = vb.builder_args(
        n_atoms=64, mode="crystal", structure="fcc", n_padded=64, seed=0, init_params=True
    )
    torch.manual_seed(0)
    return vb.build_shipped_model(args).eval()


def test_keep_slots_builds_only_those_slots_and_renumbers_ownership(model):
    R, _ = S.kernel_package()
    spec_all, facts_all = S.build_model_spec(model)
    assert spec_all.head_slots == 2 and facts_all.kept_slots is None
    spec, facts = S.build_model_spec(model, (1,))
    assert spec.head_slots == 1 and facts.kept_slots == (1,)
    assert facts.slots == (facts_all.slots[1],)
    ia, ib = facts.dataset_names.index("ds_a"), facts.dataset_names.index("ds_b")
    assert facts.dataset_to_slot[ib] == 0 and facts.dataset_to_slot[ia] == -1
    full = S._head_tables(R, model, spec_all, facts_all)
    cut = S._head_tables(R, model, spec, facts)
    for key in (
        "w_gate",
        "w_up",
        "w_down",
        "b_down",
        "e_mean",
        "e_std",
        "f_mean",
        "f_std",
        "e_refs",
    ):
        assert cut[key].shape[0] == 1 and torch.equal(cut[key][0], full[key][1]), key
    assert cut["dataset_to_slot"].tolist()[ib] == 0 and cut["dataset_to_slot"].tolist()[ia] == -1
    with pytest.raises(ValueError):
        S.build_model_spec(model, (2,))


def test_a_sliced_runtime_refuses_a_dropped_slots_dataset(model):
    _spec, facts = S.build_model_spec(model, (1,))
    rt = rt_mod.OptimizedRuntime.__new__(rt_mod.OptimizedRuntime)
    rt.facts, rt.loaded_preset = facts, "b_preset"
    ia, ib = facts.dataset_names.index("ds_a"), facts.dataset_names.index("ds_b")
    ok = SimpleNamespace(dataset_id=torch.tensor([ib]), sample_mask=torch.tensor([True]))
    rt._check_slots_loaded(ok)
    bad = SimpleNamespace(dataset_id=torch.tensor([ia]), sample_mask=torch.tensor([True]))
    with pytest.raises(rt_mod._Refused) as e:
        rt._check_slots_loaded(bad)
    assert (
        e.value.code == rt_mod.SLOT_NOT_LOADED == "slot_not_loaded"
        and "ds_a" in str(e.value)
        and "b_preset" in str(e.value)
    )
    rt.facts = S.build_model_spec(model)[1]  # unsliced: nothing refused
    rt._check_slots_loaded(bad)
