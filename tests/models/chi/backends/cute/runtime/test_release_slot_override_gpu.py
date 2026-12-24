# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Path 2 serving a NON-OWNING slot of a direct head (``OptimizedRuntime.set_slot_override``, the calculator's ``allow_non_owning_tasks``) returns that slot's prediction as canonical execution (``model.predict``) computes it, including the per-(slot, dataset) energy normaliser row: the two slots carry distinct non-identity normalisers and slot B has no stats for the batch's dataset (it falls back to its default dataset's row)."""

from __future__ import annotations

import pytest
import torch


def _gpu_ok() -> bool:
    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) not in (
        (10, 3),
        (10, 0),
        (9, 0),
        (8, 0),
    ):
        return False
    from nvalchemi_models.models.chi._kernels._operations import cute_usable

    return cute_usable()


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


def _rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-30))


@pytest.mark.skipif(not _gpu_ok(), reason="needs the CuTe bundles on a B300 / GB300 / H100 / A100")
@pytest.mark.parametrize("high_precision", [False, True], ids=["default", "high_precision"])
def test_optimized_slot_override_matches_canonical_slot(monkeypatch, high_precision):
    import tests.models.chi._v3_builders as vb
    from nvalchemi_models.models.chi._backends.cute import OptimizedOptions, load_release
    from nvalchemi_models.models.chi._inputs.packing import pack_batch
    from tests.models.chi._batches import stack_systems

    base = vb.base_cfg
    monkeypatch.setattr(
        vb,
        "base_cfg",
        lambda: {**base(), "dataset_list": ["ds_a", "ds_b"], "num_datasets_for_embedding": 2},
    )
    monkeypatch.setattr(vb, "heads_spec", lambda grad_force=False: _two_slot_heads())
    v3 = vb.v3_cfg

    def v3_two(
        a,
    ):  # the crystal mode's dense-heads-off rule names the fixture's test_ds: the same rule for both datasets
        c = v3(a)
        if "head_group_datasets" in c:
            c["head_group_datasets"] = {
                d: g for d in ("ds_a", "ds_b") for g in c["head_group_datasets"].values()
            }
        return c

    monkeypatch.setattr(vb, "v3_cfg", v3_two)
    # the small student's decoder width (768 / 3072, 8 heads): the sm90 / sm80 rows bundles are validated only at the shipped widths
    # (768 / 1024 / 1280 / 2048) and refuse the builder's default 256 typed (rows_not_native)
    args = vb.builder_args(
        n_atoms=256,
        mode="crystal",
        structure="fcc",
        n_padded=256,
        seed=0,
        init_params=True,
        hidden=768,
        intermediate=3072,
        num_heads=8,
    )
    torch.manual_seed(0)
    model = vb.build_shipped_model(args).to("cuda").eval()
    model.requires_grad_(False)
    dev = torch.device("cuda")
    batch = pack_batch(
        stack_systems([vb.make_system(args, dev)]), max_atoms_per_pack=256, fixed_num_packs=1, max_num_samples=1,
        dataset_id_to_name={0: "ds_a", 1: "ds_b"},
    ).to("cuda")  # fmt: skip
    assert int(batch.dataset_id.reshape(-1)[0]) == 0  # ds_a: owned by slot a (0)
    n = int(args.n_atoms)
    with torch.no_grad():
        preds = model.predict(batch)
    p1 = {t: (preds[f"{t}_energy"]["energy"].reshape(-1)[:1].double().clone(),
              preds[f"{t}_forces"]["forces"].reshape(1, -1, 3)[0, :n].double().clone()) for t in ("a", "b")}  # fmt: skip
    assert _rel(p1["a"][0], p1["b"][0]) > 0.05  # the slots differ (normalisers and head weights)
    got = {}
    for slot in (None, 1):
        rt = load_release(
            model=model,
            high_precision=high_precision,
            device="cuda",
            options=OptimizedOptions(cuda_graph=False),
        )
        rt.set_slot_override(slot)
        with torch.no_grad():
            r = rt.predict(batch)
        assert r.path == "release", r.path
        got[slot] = (
            r.energy.reshape(-1)[:1].double().clone(),
            r.forces.reshape(-1, 3)[:n].double().clone(),
        )  # outputs alias: clone
        rt._drop_all()
        del rt
        torch.cuda.empty_cache()
    # energies: ABSOLUTE error per atom. A relative bar on one scalar energy does not transfer between slots of different magnitude
    # (at D=768 slot a and slot b both miss canonical execution by ~2.5e-3 eV/atom, but |E_a| = 742 eV and |E_b| = 55 eV,
    # so slot b's relative error read 1.2e-2 against a bar of 4 x 8.6e-4)
    e_own = abs(float(got[None][0] - p1["a"][0])) / n
    e_k = abs(float(got[1][0] - p1["b"][0])) / n
    e_neg = abs(float(got[1][0] - p1["a"][0])) / n
    f_own, f_k, f_neg = (
        _rel(got[None][1], p1["a"][1]),
        _rel(got[1][1], p1["b"][1]),
        _rel(got[1][1], p1["a"][1]),
    )
    print(
        f"SLOT_OVERRIDE high_precision={high_precision}: owner e {e_own:.2e} eV/atom f {f_own:.2e} | slot b e {e_k:.2e} eV/atom f {f_k:.2e} | "
        f"negative e {e_neg:.2e} eV/atom f {f_neg:.2e}"
    )
    # the owner arm's own error has a fixed ceiling, so the self-calibrated bar cannot hide a break of the whole path: this random-weight
    # model measures 2.5-2.9e-3 eV/atom (bf16-rounded weights vs the fp32 model.predict) on B300 / H100 / A100; the shipped direct teacher
    # measures 6e-5 (default class) / 4e-8 (high-precision class) eV/atom, optimized execution vs canonical execution under the same override
    assert e_own < 1e-2, f"owner arm {e_own:.3e} eV/atom above the 1e-2 ceiling"
    e_bar, f_bar = max(4 * e_own, 1e-4), max(4 * f_own, 1e-3)
    assert e_k < e_bar and f_k < f_bar, (e_k, e_bar, f_k, f_bar)
    assert (
        e_neg > 10 * e_bar or f_neg > 10 * f_bar
    )  # the negative control: slot b is not the owner's prediction
