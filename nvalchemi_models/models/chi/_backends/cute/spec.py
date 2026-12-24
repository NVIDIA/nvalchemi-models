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

"""HF export -> release ``ModelSpec`` + weight packs (optimized execution loader, model side).

The release bundles take plain tensors and a frozen :class:`~nvalchemi_models.models.chi._backends.cute.planning.ModelSpec`; this module reads
the loaded HF model (config, state dict, the three derived buffers) and builds exactly those inputs through the
``*_from_state_dict`` helpers of the kernel package, reached only through the ``nvalchemi_models.models.chi._kernels`` seam.
"""

from __future__ import annotations

import importlib
from typing import Any

import torch

from nvalchemi_models.models.chi._serving.spec import (
    GRAD_KINDS,
    HeadFacts,
    ModelOutsideContract,
    _dense_dead,
    _head_group_name,
    precision_key,
)

__all__ = [
    "build_model_spec",
    "preset_head_slots",
    "build_pipeline",
    "kernel_package",
]

# The kernel package as the seam names it (``nvalchemi_models.models.chi._kernels``) and its implementation package (``nvalchemi_models.models.chi._kernels``' one import line): a
# ``ModuleNotFoundError`` for one of these (or a parent) is "package absent". When the kernels ship from their own repository, add its name.
_KERNEL_PACKAGES = (
    "nvalchemi_models.models.chi._backends.cute.planning",
    "nvalchemi_models.models.chi._kernels",
)


def _package_absent(exc: BaseException) -> bool:
    """Whether ``exc`` (raised importing ``nvalchemi_models.models.chi._kernels``) says the kernel package itself is not installed: a ``ModuleNotFoundError`` whose
    ``name`` is the package or a parent of it. A missing SUBMODULE inside the package, a missing dependency of it (``cutlass``), any other
    ImportError / AttributeError / DSL error is a broken install, not an absent one."""
    name = getattr(exc, "name", None) if isinstance(exc, ModuleNotFoundError) else None
    return bool(name) and any(pkg == name or pkg.startswith(name + ".") for pkg in _KERNEL_PACKAGES)


def kernel_package() -> tuple[Any | None, str | None]:
    """``(release module, None)`` when the release kernel package imports, ``(None, reason)`` when it is ABSENT (a ``ModuleNotFoundError`` of
    the package itself: the extractable-package contract, canonical execution serves). Any other import failure (an ImportError inside the package, a
    broken DSL import, an AttributeError) PROPAGATES with its traceback: a broken kernel install is an error, never a silent canonical execution."""
    try:
        return importlib.import_module("nvalchemi_models.models.chi._backends.cute.planning"), None
    except ModuleNotFoundError as exc:
        if not _package_absent(exc):
            raise
        return None, f"release kernel package unavailable ({type(exc).__name__}: {str(exc)[:200]})"


def build_model_spec(model, keep_slots: tuple[int, ...] | None = None) -> tuple[Any, HeadFacts]:
    """``(ModelSpec, HeadFacts)`` of a loaded ``ChiForAtomisticsBase`` (single stacked head group, list-gated v3). ``keep_slots``: the head
    slots to build (a preset's load-time slice, :func:`preset_head_slots`); None = every slot."""
    R, why = kernel_package()
    if R is None:
        raise RuntimeError(why)
    cfg = model.config
    if not cfg.head_cutoff_caps:
        raise ModelOutsideContract(
            "the release pipeline needs head_cutoff_caps (a v3 cutoff-group model)"
        )
    name = _head_group_name(model)
    group = model.heads[name]
    hs = dict(cfg.heads[name])
    kind, slots = hs["kind"], list(hs["slots"])
    d2s_full = tuple(int(v) for v in group.dataset_to_slot.cpu().tolist())
    if keep_slots is not None:
        keep = tuple(int(k) for k in keep_slots)
        if not keep or len(set(keep)) != len(keep) or any(not 0 <= k < len(slots) for k in keep):
            raise ValueError(
                f"keep_slots {keep_slots} is not a set of the model's {len(slots)} head slots"
            )
        new = {old: i for i, old in enumerate(keep)}
        slots = [slots[k] for k in keep]
        d2s = tuple(new.get(k, -1) if k >= 0 else -1 for k in d2s_full)
    else:
        keep, d2s = None, d2s_full
    e_tr = next(
        (
            s["energy_normalizer"].get("transform", "linear")
            for s in slots
            if isinstance(s.get("energy_normalizer"), dict)
        ),
        "linear",
    )
    names = sorted(set(cfg.dataset_list))
    spec = R.ModelSpec(
        hidden=int(cfg.hidden_size), heads=int(cfg.num_attention_heads), head_dim=int(cfg.head_dim),
        layers=int(cfg.num_hidden_layers), mlp_dim=int(cfg.intermediate_size),
        cutoff_caps=tuple(float(c) for c in cfg.head_cutoff_caps),
        group_heads=tuple(int(g) for g in cfg.head_group_sizes_resolved),
        head_slots=len(slots), head_kind="gradient" if kind in GRAD_KINDS else "direct",
        with_stress=kind.endswith("_stress"), energy_transform=e_tr, num_elements=int(cfg.max_num_elements),
        num_datasets=len(names),
    )  # fmt: skip
    facts = HeadFacts(
        name=name,
        kind=kind,
        slots=tuple(slots),
        dataset_names=tuple(names),
        dataset_to_slot=d2s,
        dense_dead=_dense_dead(cfg, names),
        intermediate=int(group.head.intermediate_size),
        kept_slots=keep,
    )
    return spec, facts


# the head group's state-dict tensors with a leading slot dimension K (``head_weights`` module docstring): a preset's slice selects rows
_SLOT_LEADING = (
    "head.gate_W", "head.up_W", "head.down_W", "head.down_b",
    "energy_transform.normalizer.mean_table", "energy_transform.normalizer.rmsd_table",
    "forces_transform.normalizer.mean_table", "forces_transform.normalizer.rmsd_table",
    "stress_transform.normalizer.mean_table", "stress_transform.normalizer.rmsd_table",
    "energy_transform.element_references.refs_table",
)  # fmt: skip


def preset_head_slots(model, preset: str | None) -> tuple[int, ...] | None:
    """The head slots a preset routes to: the owning slot of the preset's dataset, plus the plain dataset's
    for a composition-routed +U preset (K = 2). None: no preset, a format-1 export (no presets table), or a preset dataset without an
    owning slot (the unsliced build serves it as before)."""
    if preset is None:
        return None
    from nvalchemi_models.models.chi._presets import presets_of, resolve_preset

    if not presets_of(model.config):
        return None
    p = resolve_preset(model.config, preset)
    group = model.heads[_head_group_name(model)]
    d2s = [int(v) for v in group.dataset_to_slot.cpu().tolist()]
    ids = [p.dataset_id] + ([p.plain_dataset_id] if p.plain_dataset_id is not None else [])
    owners = [d2s[i] for i in ids]
    if any(o < 0 for o in owners):
        return None
    return tuple(sorted(set(owners)))


def _rbf_floors(cfg) -> tuple[float, ...]:
    """``cfg.disp_rbf_width_floor`` (None | float | per-group list) as one floor per embedding group (empty = none)."""
    f = getattr(cfg, "disp_rbf_width_floor", None)
    if f is None:
        return ()
    n = len(cfg.embed_cutoff_caps)
    return (float(f),) * n if isinstance(f, (int, float)) else tuple(float(v) for v in f)


def _embedding_pack(R, model, spec) -> dict:
    cfg, inner = model.config, model.model
    emb = inner.embed_tokens
    return R.embedding_weights_from_state_dict(
        model.state_dict(), spec, embed_caps=tuple(float(c) for c in cfg.embed_cutoff_caps),
        rbf_radius_scale=float(cfg.embed_group_rbf_radius_scale), rbf_width_floor=_rbf_floors(cfg),
        dataset_head_mask=inner.dataset_head_mask,
        dataset_embed_group_mask=emb.dataset_embed_group_mask, dataset_to_group=getattr(emb, "dataset_to_group", None),
    )  # fmt: skip


def _head_tables(R, model, spec, facts: HeadFacts) -> dict:
    cfg, name = model.config, facts.name
    group = model.heads[name]
    sd = {
        k: v
        for k, v in model.state_dict().items()
        if k == "model.norm.weight" or k.startswith(f"heads.{name}.")
    }
    if (
        facts.kept_slots is not None
    ):  # a preset's slice: only its slots' rows of every slot-leading tensor
        p = f"heads.{name}."
        for suffix in _SLOT_LEADING:
            key = p + suffix
            if key in sd:
                t = sd[key]
                sd[key] = t.index_select(
                    0, torch.tensor(facts.kept_slots, dtype=torch.long, device=t.device)
                )
    tables = R.head_tables_from_state_dict(
        sd, spec, list(facts.slots), list(facts.dataset_names), group=name, eps=float(cfg.rms_norm_eps),
        head_down_mult=getattr(cfg, "head_down_mult", None),
        head_down_mult_ref_fan_in=int(getattr(cfg, "head_down_mult_ref_fan_in", 4096)),
    )  # fmt: skip
    scale = float(group.head.down_scale)
    if abs(tables["down_scale"] - scale) > 1e-12 * max(1.0, abs(scale)):
        raise ModelOutsideContract(
            f"head down_scale mismatch: tables {tables['down_scale']} vs model {scale}"
        )
    return tables


def build_pipeline(
    model,
    precision: str,
    spec,
    facts: HeadFacts,
    *,
    native: bool = True,
    workspace_budget_mb: int | None = None,
):
    """The :class:`~nvalchemi_models.models.chi._backends.cute.planning.OptimizedPipeline` of a loaded model: weight packs from its state dict
    (bf16 resident layer pack, the head / embedding tables), constants and embedding options from its config."""
    R, why = kernel_package()
    if R is None:
        raise RuntimeError(why)
    cfg = model.config
    dev = next(model.parameters()).device
    consts = R.LayerConsts(
        eps=float(cfg.rms_norm_eps), bias_min_value=float(cfg.linear_bias_min_value),
        dv_cubic_scale=float(cfg.attn_dir_value_cubic_scale),
    )  # fmt: skip
    sd = model.state_dict()
    weights = R.PipelineWeights(
        embedding=_embedding_pack(R, model, spec),
        layers=R.layer_weight_pack(sd, spec, consts, device=dev),
        head=R.prepare_head_weights(_head_tables(R, model, spec, facts), spec, device=dev),
    )
    emb_opts = {
        "embed_groups": len(cfg.embed_cutoff_caps), "rbf_count": int(cfg.disp_rbf_count),
        "readout_hidden": int(cfg.pairwise_disp_hidden_size), "list_cutoff": float(cfg.envelope_cutoff_max),
        "eps": float(cfg.rms_norm_eps),
    }  # fmt: skip
    pipe = R.OptimizedPipeline(
        spec, precision_key(precision), weights, consts, native=native,
        workspace_budget_mb=workspace_budget_mb, embedding=emb_opts,
    )  # fmt: skip
    if getattr(
        cfg, "head_group_datasets", None
    ):  # the model declares which datasets run the dense group: every pipeline entry refuses periodic + dense
        pipe.dense_live_datasets = torch.tensor(
            [not d for d in facts.dense_dead], dtype=torch.bool, device=dev
        )
    return pipe
