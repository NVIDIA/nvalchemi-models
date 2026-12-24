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

"""The tiny random-weight v3 list-model builders of the tests and the dev smokes / benches."""

from __future__ import annotations

import os
import sys

try:  # the synthetic-system helpers live in the inference package (absent from the torch-only tree)
    from tests.models.chi._systems import (  # noqa: F401
        builder_args,
        make_system,
        pack_systems,
    )
except ImportError:  # pragma: no cover
    pass


# the run-shape helpers of the builders and the smokes
def list_slots_arg(args):
    """``args.list_slots``: None (1024, today), ``"auto"`` or an int (``model.list_slots``, ``list_capacity``)."""
    v = getattr(args, "list_slots", None)
    if v in (None, "", "1024", "max"):
        return None
    return "auto" if str(v).lower() == "auto" else int(v)


def dense_heads_on(args) -> bool:
    """``args.dense_heads``: ``on`` / ``off``, or ``auto`` = on for molecules, off for crystals (production masks the dense
    30 A group for periodic datasets)."""
    mode = getattr(args, "dense_heads", "auto")
    return mode == "on" or (mode == "auto" and args.mode == "molecule")


def pick_dataset(config, dense_heads: bool) -> tuple[str, int]:
    """``(name, dataset_id)`` of the dataset a smoke's system runs as: the batch's dataset decides which head groups are
    live (``head_group_datasets``) and which slot owns it -- a dataset restricted to group 0 (periodic, dense heads off)
    without ``dense_heads``, one with every group otherwise. The id is the model's namespace, ``sorted(dataset_list)``."""
    names = list(config.dataset_list or ["test_ds"])
    hgd = dict(getattr(config, "head_group_datasets", None) or {})
    pick = [d for d in names if (tuple(hgd.get(d, ())) == (0,)) != dense_heads] or names
    return pick[0], sorted(set(names)).index(pick[0])


def pick_tasks(config, dataset_name: str) -> tuple[str, str]:
    """``(energy_task, forces_task)`` of the stacked slot that OWNS ``dataset_name`` (trained exports carry several
    levels of theory in one stack, e.g. omega_b97m_v_* / pbe_* / rpbe_*; the fixture's slot is energy / forces)."""
    from nvalchemi_models.models.chi._heads.kinds import slot_owned_dataset_names

    heads = getattr(config, "heads", None) or {}
    first = None
    for spec in heads.values():
        for slot in spec.get("slots", []) if isinstance(spec, dict) else []:
            tasks = (str(slot.get("energy_task", "energy")), str(slot.get("forces_task", "forces")))
            first = first or tasks
            stats = [
                (slot.get(f"{prop}_normalizer") or {}).get("dataset_stats")
                for prop in ("energy", "forces", "stress")
            ]
            if dataset_name in slot_owned_dataset_names(slot.get("datasets"), stats):
                return tasks
    return first or ("energy", "forces")


# The init-param guard: a random-weight model has
# INIT envelope params (list [5, 7.5, 5, -23], dense [29, 7.5, 5, -23] on every layer) that no trained model has, and the kernels branch
# on those values (DC_C1MAX 12, SPARSE_C1 6.5, c1 > 29, beta == 5.0 fast paths). A bench / A-B / battery / install check that builds one
# prints INIT_PARAMS_BANNER and refuses unless the caller opted in: CHI_INIT_PARAMS=1 (tests/conftest.py sets it for pytest and its
# subprocesses) or ``--init-params`` (``args.init_params``). Real evidence comes from ``--checkpoint <export>``.
INIT_PARAMS_ENV = "CHI_INIT_PARAMS"
INIT_PARAMS_BANNER = (
    "INIT PARAMS: not valid for speed or install evidence (random weights, init envelope params on every layer; "
    "pass --checkpoint <export> for real-model evidence)"
)


def require_init_opt_in(what: str, opted: bool = False) -> None:
    """Print :data:`INIT_PARAMS_BANNER` for ``what`` and raise ``SystemExit`` unless the init-param model was asked for explicitly
    (``opted`` = the tool's ``--init-params``, or ``CHI_INIT_PARAMS=1``)."""
    print(f"[{what}] {INIT_PARAMS_BANNER}", file=sys.stderr, flush=True)
    if opted or os.environ.get(INIT_PARAMS_ENV) == "1":
        return
    raise SystemExit(
        f"[{what}] refusing to build an init-param (random-weight) model without an explicit opt-in: pass --checkpoint <export> "
        f"for real-model evidence, or {INIT_PARAMS_ENV}=1 / --init-params for a correctness-only run"
    )


__all__ = [
    "INIT_PARAMS_BANNER",
    "INIT_PARAMS_ENV",
    "SHIPPED_EMBED_DIMS",
    "SIZES",
    "base_cfg",
    "build_model",
    "build_shipped_model",
    "builder_args",
    "dense_heads_on",
    "embedding_plans",
    "heads_spec",
    "list_slots_arg",
    "make_system",
    "pack_systems",
    "pick_dataset",
    "pick_tasks",
    "require_fused_embedding_fused",
    "require_init_opt_in",
    "v3_cfg",
]

# The v3 shape ladder: the attention layer is pinned by the list kernels (24 x 128
# heads, 12 + 12), width / MLP / depth vary. ``--size`` picks a rung (and overrides --hidden/--intermediate/--layers).
SIZES = {
    "A": (512, 2048, 6),  # 72M
    "B": (640, 2560, 8),  # 124M
    "C": (768, 3072, 10),  # 195M
    "D": (1024, 4096, 12),  # 349M
    "E": (1280, 5120, 14),  # 564M
    "F": (1536, 6144, 16),  # 848M
    "G": (2048, 8192, 16),  # 1.35B
    "H": (2048, 8192, 20),  # 1.67B (production)
}


def heads_spec(grad_force: bool = False) -> dict:
    """A 1-slot stacked energy + force head with identity normalisers (the test fixture's shape): direct, or the
    gradient head (forces = -dE/dpos through the list kernels' geometry gradients) with ``grad_force``."""
    stats = {"test_ds": {"mean": 0.0, "std": 1.0}}
    norm = {"transform": "linear", "default_dataset": "test_ds", "dataset_stats": stats}
    slot = {
        "energy_task": "energy",
        "forces_task": "forces",
        "energy_normalizer": norm,
        "forces_normalizer": None if grad_force else dict(norm),
    }
    kind = "stacked_gradient_energy_force" if grad_force else "stacked_direct_energy_force"
    return {"ef_stack": {"kind": kind, "slots": [slot]}}


def base_cfg() -> dict:
    """The tests' small ``ChiSettings`` defaults (``tests/conftest.py::_tiny_chi_config_kwargs``), inlined so the
    container image (no pytest) can build the model."""
    return {
        "max_num_elements": 20,
        "learnable_cutoff_init": 6.0,
        "num_datasets_for_embedding": 1,
        "regress_forces": True,
        "regress_stress": False,
        "direct_forces": True,
        "dataset_list": ["test_ds"],
        "rms_norm_eps": 1e-6,
        "use_compile": False,
        "head_intermediate_scale": 2.0,
    }


def v3_cfg(args) -> dict:
    """The v3 list layer's ``ChiSettings`` fields at ``args.hidden / intermediate / layers`` (the fused list layer's contract,
    ``ChiSettings.uses_list_attention``), packed for ``args.n_padded`` atoms. ``args.num_heads`` (optional, default 24): H heads in two
    equal groups (the head envelope H in {8, 16, 24, 32})."""
    heads = int(getattr(args, "num_heads", None) or 24)
    return {
        "lattice_max_neighbors": 1024,
        "list_slots": list_slots_arg(args),
        "linear_bias_min_value": -23.0,
        # the shipped models' embedding: two cutoff groups [6, 30] A with 128 FROZEN
        # Gaussians each on [0, 0.8 cap] -- the shape the disp-moments kernels (dm_fwd / dm_bwd) are compiled for
        "disp_rbf_count": 128,
        "embed_cutoff_caps": [6.0, 30.0],
        "embed_group_rbf_radius_scale": 0.8,
        "envelope_cutoff_max": 6.0,
        "hidden_size": args.hidden,
        "intermediate_size": args.intermediate,
        "num_hidden_layers": args.layers,
        "num_attention_heads": heads,
        "head_dim": 128,
        "attn_radial_gate": 4,
        "attn_radial_gate_lmax": 3,
        "attn_radial_gate_clamp": 10.0,
        "attn_dir_value": True,
        "attn_dir_value_lmax": 3,
        "attn_dir_value_cubic_scale": 1.0 / 36.0,
        "head_cutoff_caps": [6.0, 30.0],
        "head_group_sizes": [heads // 2, heads - heads // 2],
        "head_group_cutoff_init": [5.0, 29.0],
        "max_atoms_per_pack": args.n_padded,
        "kernel_precision": str(getattr(args, "kernel_precision", None) or "bf16"),
        # production masks the dense 30 A heads OFF for periodic datasets (head_group_slots -> head_group_datasets);
        # dense_heads "auto" does the same for the crystal mode, so a periodic box does not pay for ~9k dense keys per row
        **({"head_group_datasets": {"test_ds": [0]}} if not dense_heads_on(args) else {}),
    }


# The SHIPPED embedding dims (the shipped teacher and every student): the fused FUSED_EMBEDDING embedding forward is gated
# on exactly (G, NB, HD) = (2, 128, 512) and a 110-element table (_backends/cute/embedding/fused.py ``_reason``). The default random-weight model here
# keeps the tests' small dims (max_num_elements 20, pairwise_disp_hidden_size default 128), so FUSED_EMBEDDING REFUSES it (out_of_gated_range) and the
# embedding runs the unfused moments + readout: right for unit tests, WRONG for any probe that claims to measure the production route (three
# probes measured the unfused route by accident, Build those with ``shipped_dims`` (:func:`build_shipped_model`) and check
# the route with :func:`require_fused_embedding_fused`.
SHIPPED_EMBED_DIMS = {
    "embed_cutoff_caps": [6.0, 30.0],
    "disp_rbf_count": 128,
    "pairwise_disp_hidden_size": 512,
    "max_num_elements": 110,
}


def build_shipped_model(args):
    """:func:`build_model` with the shipped embedding dims (:data:`SHIPPED_EMBED_DIMS`): the model a production-route probe must use."""
    args.shipped_dims = True
    return build_model(args)


def embedding_plans(rt) -> list[dict]:
    """The embedding stage plans of every bucket of a release runtime (after its first call): stage, impl, ``fused_embedding_miss`` and the fused_embedding notes."""
    rows = []
    for b in list(getattr(rt, "_buckets", {}).values()):
        for name, sp in b.plan.stage_plans.items():
            if name.startswith("embedding"):
                o = getattr(sp, "options", {}) or {}
                rows.append({"stage": name, "impl": o.get("impl"), "fused_embedding_miss": o.get("fused_embedding_miss"),
                             "fused_embedding_notes": [str(n) for n in getattr(sp, "notes", ()) if "fused_embedding" in str(n).lower()][:4]})  # fmt: skip
    return rows


def require_fused_embedding_fused(rt, what: str = "probe") -> list[dict]:
    """Print the embedding plan of ``rt`` (call it after the first predict) and RAISE unless every embedding forward runs the fused FUSED_EMBEDDING
    (``impl['fused_embedding'] == 'fused_embedding_fused'``): a production-route measurement on the unfused embedding is a different route."""
    rows = embedding_plans(rt)
    print(f"[{what}] embedding plan: {rows}", flush=True)
    fwd = [r for r in rows if r["stage"] == "embedding_fwd"]
    if not fwd or any(
        (r["impl"] or {}).get("fused_embedding") != "fused_embedding_fused" for r in fwd
    ):
        raise RuntimeError(
            f"[{what}] the embedding forward is NOT on the fused FUSED_EMBEDDING (production) route: {fwd or rows}. A random-weight model needs the "
            "shipped dims (tests/_v3_builders.build_shipped_model / SHIPPED_EMBED_DIMS); an export outside them is a real FUSED_EMBEDDING miss."
        )
    return rows


def build_model(args):
    """The random-weight v3 list model of ``args`` (direct heads, or the gradient head with ``args.grad_force``). A trained model
    is a native checkpoint: ``ChiModel.from_checkpoint``."""
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings

    if getattr(args, "checkpoint", None):
        raise ValueError(
            "build_model builds random-weight models; load a trained one with ChiModel.from_checkpoint"
        )
    require_init_opt_in("build_model", bool(getattr(args, "init_params", False)))
    extra = {"direct_forces": not args.grad_force}
    dims = SHIPPED_EMBED_DIMS if getattr(args, "shipped_dims", False) else {}
    cfg = ChiSettings(
        **{**base_cfg(), **v3_cfg(args), **dims, **extra, "heads": heads_spec(args.grad_force)}
    )
    return ChiForAtomisticsBase(cfg)
