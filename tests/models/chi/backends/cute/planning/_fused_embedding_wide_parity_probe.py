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
"""Subprocess body of ``test_fused_embedding_wide_rows_gpu.py``: the FUSED_EMBEDDING embedding backward (default, or wide-from-list) against the oracle (``fused_embedding=False``, unfused readout; ``long_range_via_list=True`` for the wide mode) on one cubic periodic pack of a native gradient checkpoint (``ChiModel.from_checkpoint``), with the wide groups' clamped cutoffs set <= the list cutoff on both arms and embed group 1 live for every dataset."""

from __future__ import annotations

import json
import math
import sys

import torch

BAR = 5e-5


def _model_spec(cfg):
    from nvalchemi_models.models.chi._backends.cute import planning as R

    return R.ModelSpec(
        hidden=int(cfg.hidden_size), heads=int(cfg.num_attention_heads), head_dim=int(cfg.head_dim),
        layers=int(cfg.num_hidden_layers), mlp_dim=int(cfg.intermediate_size),
        cutoff_caps=tuple(float(c) for c in cfg.head_cutoff_caps),
        group_heads=tuple(int(g) for g in cfg.head_group_sizes_resolved),
        num_elements=int(cfg.max_num_elements), num_datasets=max(1, len(cfg.dataset_list or [1])),
    )  # fmt: skip


def _plan_opts(cfg) -> dict:
    return {
        "embed_groups": len(cfg.embed_cutoff_caps), "rbf_count": int(cfg.disp_rbf_count),
        "readout_hidden": int(cfg.pairwise_disp_hidden_size), "list_cutoff": float(cfg.envelope_cutoff_max),
        "eps": float(cfg.rms_norm_eps),
    }  # fmt: skip


def _embed_weights(model, spec):
    from nvalchemi_models.models.chi._backends.cute.embedding.weights import (
        embedding_weights_from_state_dict,
    )

    cfg = model.config
    inner = model.model
    emb = inner.embed_tokens
    return embedding_weights_from_state_dict(
        model.state_dict(), spec, embed_caps=tuple(float(c) for c in cfg.embed_cutoff_caps),
        rbf_radius_scale=float(cfg.embed_group_rbf_radius_scale), dataset_head_mask=inner.dataset_head_mask,
        dataset_embed_group_mask=emb.dataset_embed_group_mask,
        dataset_to_group=getattr(emb, "dataset_to_group", None),
    )  # fmt: skip


def _list_slots(model, batch) -> int:
    """The image-list width the model's own preprocess builds for ``batch`` (the slot count the plans are sized for)."""
    from nvalchemi_models.models.chi._geometry.preprocess import data_preprocess

    ids, _attn, _disp, _oc = data_preprocess(batch, model.config)
    return int(ids.nbr_dist.shape[2])


def _build(export: str, n_atoms: int):
    import tests.models.chi._v3_builders as vb
    from nvalchemi_models.models.chi import ChiModel

    model = ChiModel.from_checkpoint(export, device="cuda").potential.eval()
    name, ds = vb.pick_dataset(
        model.config, False
    )  # periodic cell: the dataset whose dense heads are masked off (group 1 is forced live below)
    ns = vb.builder_args(
        n_atoms=n_atoms, mode="crystal", structure="lattice", elements="29,8,14", grad_force=True, list_slots=768,
        dataset_name=name, dataset_id=ds,
    )  # fmt: skip
    ns.n_padded = max(int(math.ceil(n_atoms / 128) * 128), 128)
    torch.set_float32_matmul_precision(
        "highest"
    )  # the inference loader's setting: true fp32, TF32 off
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    batch = vb.pack_systems(vb.make_system(ns, "cuda"), ns.n_padded, dataset_name=ns.dataset_name)
    return model, batch


def _arm(model, batch, slots, cot, opts):
    from nvalchemi_models.models.chi._backends.cute import planning as R
    from nvalchemi_models.models.chi._backends.cute.embedding import stage as E

    cfg = model.config
    spec = _model_spec(cfg)
    dev = batch.pos.device
    p, n = batch.pos.shape[:2]
    s = int(batch.cell.shape[0])
    high_precision, arch = R.PrecisionClass.HIGH_PRECISION, R.device_arch(dev)
    base = _plan_opts(cfg)
    plan = E.embedding_fwd_plan(
        spec,
        high_precision,
        arch,
        rows=p * n,
        packs=p,
        samples=s,
        slots=slots,
        want_saved=True,
        device=dev,
        **{**base, **opts},
    )
    arena, outs = E.embedding_arena(plan, dev), E.embedding_fwd_outputs(plan, dev)
    w = _embed_weights(model, spec)
    inp = R.EmbeddingFwdInputs(
        pos=batch.pos.detach().contiguous(), cell=batch.cell.detach(), pbc=batch.pbc,
        atomic_numbers=batch.atomic_numbers, sample_id=batch.sample_id, dataset_id=batch.dataset_id,
        charge=batch.charge, spin=batch.spin,
    )  # fmt: skip
    ep = w["env_params"].clone()
    ep[1:, 0] = min(float(ep[1:, 0].max()), base["list_cutoff"])
    w["env_params"] = ep
    w["dataset_embed_group_mask"] = torch.ones_like(
        w["dataset_embed_group_mask"]
    )  # group 1 live (else vacuous)
    with torch.no_grad():
        E.embedding_fwd_run(plan, inp, outs, w, arena)
    bplan = E.embedding_bwd_plan(
        spec, high_precision, arch, rows=p * n, packs=p, samples=s, slots=slots, device=dev,
        **{**base, "fused_embedding_zero_dxn0": True, "fused_embedding_zero_dpos_acc": True, **opts},
    )  # fmt: skip
    barena, bouts = E.embedding_arena(bplan, dev), E.embedding_bwd_outputs(bplan, dev)
    acc = torch.zeros((p, n, slots, 3), device=dev)
    bouts.virial.zero_()
    with torch.no_grad():
        E.embedding_bwd_run(
            bplan,
            R.EmbeddingBwdInputs(
                dx0=cot.contiguous(),
                d_nbr_disp_acc=acc,
                saved=outs.saved,
                geom=outs.geom,
                x0=outs.x0,
                cell=batch.cell,
            ),
            bouts,
            w,
            barena,
        )
    torch.cuda.synchronize()
    return {
        "x0": outs.x0.clone(),
        "dpos": bouts.dpos.clone(),
        "virial": bouts.virial.clone(),
        "impl": (plan.options.get("impl"), bplan.options.get("impl")),
        "wide": (
            bool(plan.options.get("fused_embedding_long_range_from_list")),
            bool(bplan.options.get("fused_embedding_long_range_from_list")),
        ),
        "g1": float(outs.saved.occ.view(-1, 2, outs.saved.occ.shape[-1])[:, 1].abs().max()),
    }


def main() -> int:
    from nvalchemi_models.models.chi._backends.cute import planning as R

    export, sizes = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
    plain = "--plain" in sys.argv[3:]
    torch.cuda.set_device(0)
    oracle = {
        "fused_embedding": False,
        "reference_readout": True,
    }  # the unfused readout ON PURPOSE (a native plan refuses it otherwise)
    fused_embedding = {"fused_embedding": True}
    if not plain:
        oracle["long_range_via_list"] = True
        fused_embedding["fused_embedding_long_range_from_list"] = True
    ok = True
    for n_atoms in sizes:
        model, batch = _build(export, n_atoms)
        cfg = model.config
        cfg.regress_stress, cfg.direct_forces = True, False
        p, n = batch.pos.shape[:2]
        with torch.no_grad():
            slots = _list_slots(model, batch)
        g0 = torch.Generator(device="cuda").manual_seed(3)
        cot = torch.randn(
            (p * n, int(cfg.hidden_size)), generator=g0, device="cuda"
        ) * batch.atom_mask.reshape(-1, 1)
        ref, got = (
            _arm(model, batch, slots, cot, oracle),
            _arm(model, batch, slots, cot, fused_embedding),
        )
        rec = {"N": n_atoms, "M": p * n, "C": slots, "arch": str(R.device_arch(batch.pos.device)), "plain": plain,
               "impl_oracle": ref["impl"], "impl_fused_embedding": got["impl"], "wide_fwd_bwd": got["wide"], "g1_live": got["g1"]}  # fmt: skip
        okc = (
            (plain or got["g1"] > 0)
            and "fused_embedding" in str(got["impl"][0])
            and "fused_embedding_bwd" in str(got["impl"][1])
            and (not any(got["wide"]) if plain else all(got["wide"]))
        )
        live = batch.atom_mask.bool().reshape(-1)
        nat = float(batch.atom_mask.sum())
        scale = max(float(ref["dpos"].abs().max()), 1e-30)
        for k in ("x0", "dpos", "virial"):
            x, y = ref[k], got[k]
            if k == "dpos":
                x, y = x.reshape(-1, 3)[live], y.reshape(-1, 3)[live]
            d = (x.double() - y.double()).abs()
            sc = (
                max(1.0, float(x.abs().max()))
                if k == "x0"
                else (scale if k == "dpos" else scale * nat)
            )
            rec[k] = {
                "max_rel": float(d.max()) / sc,
                "rms_rel": float(d.square().mean().sqrt()) / sc,
            }
            okc &= rec[k]["max_rel"] <= BAR and rec[k]["rms_rel"] <= BAR
        rec["pass"] = bool(okc)
        ok &= okc
        print("PROBE " + json.dumps(rec, default=str), flush=True)
        del model, batch, ref, got
        torch.cuda.empty_cache()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
