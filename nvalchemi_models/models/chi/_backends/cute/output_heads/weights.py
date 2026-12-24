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

"""Head weight / table pack of the release ``head_fwd`` bundle (one stacked head group).

``head_tables_from_state_dict`` is a PURE function: an HF ``state_dict`` plus the slot specs of the head group in, a plain
``dict`` of tensors and scalars out (the *table dict*). ``prepare_head_weights`` turns that dict into the resident
:class:`HeadWeights` pack the bundles read (contiguous device tensors, the derived effective down projection, flat
reference table, fp32 forces / stress tables, the 110-wide reference table of the small kernel).

Table dict keys (``HEAD_TABLE_KEYS``; ``K`` slots, ``D`` hidden, ``I`` head intermediate, ``OUT`` head output width,
``DS`` datasets, ``Z`` reference table width):

====================  =====================  ==========================================================================
key                   shape / type           HF state-dict source
====================  =====================  ==========================================================================
``g_final``           ``(D,)`` fp32          ``model.norm.weight`` (the final RMSNorm gain)
``w_gate``, ``w_up``  ``(K, D, I)`` fp32     ``heads.<g>.head.gate_W`` / ``.up_W``
``w_down``            ``(K, I, OUT)`` fp32   ``heads.<g>.head.down_W`` AS STORED (the effective matrix is ``down_scale *``)
``b_down``            ``(K, OUT)`` fp32      ``heads.<g>.head.down_b``
``e_mean``, ``e_std``  ``(K, DS)`` fp64      ``heads.<g>.energy_transform.normalizer.mean_table`` / ``.rmsd_table``
``e_refs``            ``(K, DS, Z)`` fp64    ``heads.<g>.energy_transform.element_references.refs_table``
``f_mean``, ``f_std``  ``(K, DS)`` fp64      ``heads.<g>.forces_transform.normalizer.{mean,rmsd}_table`` (direct heads)
``s_mean``, ``s_std``  ``(K, DS)`` fp64      ``heads.<g>.stress_transform.normalizer.{mean,rmsd}_table`` (direct EFS heads)
``dataset_to_slot``   ``(DS,)`` int64        NOT in the state dict (non-persistent buffer): rebuilt from the slot specs
``eps``               float                  ``config.rms_norm_eps`` (argument, default 1e-6)
``down_scale``        float                  ``head_down_mult * ref_fan_in / I`` or 1.0 (arguments)
``e_transform``       str                    slot specs: ``energy_normalizer.transform`` (``linear`` | ``arcsinh_atom``)
``f_transform``       str                    slot specs: ``forces_normalizer.transform`` (``linear`` | ``arcsinh`` | ``arcsinh_norm``)
``s_transform``       str                    slot specs: ``stress_normalizer.transform`` (``linear`` | ``arcsinh``)
====================  =====================  ==========================================================================

A branch without a transform (no normalizer / no element references in the model) gets the identity tables (mean 0, std 1,
refs 0) and ``linear``, exactly like the model's identity cells; so does every (slot, dataset) cell the normalizer did not
register. The slot specs are the per-slot dicts of the head group's YAML (``derive_heads_spec``): the keys read are
``datasets`` (explicit ownership) and ``energy_normalizer`` / ``forces_normalizer`` / ``stress_normalizer`` (each a mapping
with ``transform`` and ``dataset_stats``). Dataset ids are ``sorted(dataset_list)`` indices, the model's namespace.

The ownership rule (``dataset_to_slot``) is the model's single source ``core.head_kinds.slot_owned_dataset_names``
re-stated here (the kernel package may not import the model): a slot owns its explicit ``datasets``, else the FIRST
non-empty per-property ``dataset_stats`` (energy -> forces -> stress); a dataset claimed by two slots is an error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models.models.chi._backends.cute.planning.contracts import ModelSpec

__all__ = [
    "ENERGY_TRANSFORMS",
    "FORCES_TRANSFORMS",
    "HEAD_TABLE_KEYS",
    "STRESS_TRANSFORMS",
    "HeadWeights",
    "head_tables_from_state_dict",
    "prepare_head_weights",
]

ENERGY_TRANSFORMS = ("linear", "arcsinh_atom")
FORCES_TRANSFORMS = ("linear", "arcsinh", "arcsinh_norm")
STRESS_TRANSFORMS = ("linear", "arcsinh")
SMALL_REF_WIDTH = 110  # the small kernel indexes a 110-wide reference table by Z (Z < 110)
HEAD_TABLE_KEYS = (
    "g_final", "w_gate", "w_up", "w_down", "b_down",
    "e_mean", "e_std", "e_refs", "f_mean", "f_std", "s_mean", "s_std", "dataset_to_slot",
    "eps", "down_scale", "e_transform", "f_transform", "s_transform",
)  # fmt: skip


def _owned(slot: Mapping[str, Any]) -> list[str]:
    explicit = [str(d) for d in (slot.get("datasets") or ())]
    if explicit:
        return explicit
    for prop in ("energy", "forces", "stress"):
        norm = slot.get(f"{prop}_normalizer")
        stats = norm.get("dataset_stats") if isinstance(norm, Mapping) else None
        if stats:
            return [str(d) for d in stats]
    return []


def _branch_transform(
    slots: Sequence[Mapping[str, Any]], prop: str, allowed: tuple[str, ...]
) -> str:
    """The transform of a branch = the first slot's normalizer that has one (the model's ``_build_branch`` rule)."""
    for slot in slots:
        norm = slot.get(f"{prop}_normalizer")
        if isinstance(norm, Mapping):
            t = str(norm.get("transform", "linear"))
            if t not in allowed:
                raise ValueError(
                    f"{prop} transform {t!r} is outside the release head contract {allowed}"
                )
            return t
    return "linear"


def head_tables_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    spec: ModelSpec,
    slots: Sequence[Mapping[str, Any]],
    dataset_list: Sequence[str],
    *,
    group: str,
    eps: float = 1e-6,
    head_down_mult: float | None = None,
    head_down_mult_ref_fan_in: int = 4096,
    norm_key: str = "model.norm.weight",
) -> dict[str, Any]:
    """HF ``state_dict`` + slot specs -> the table dict of one stacked head group (module docstring: the key list).

    Args:
        state_dict: The HF model's state dict (CPU or device tensors; not copied here).
        spec: The model (head slots, kind, energy transform, dataset / element table sizes are validated against it).
        slots: The ``K`` slot dicts of the head group (see the module docstring).
        dataset_list: Dataset names; ids are ``sorted`` indices (``len`` = ``spec.num_datasets``).
        group: Head group name: the ``<g>`` of ``heads.<g>.*``.
        eps: ``config.rms_norm_eps``.
        head_down_mult: ``config.head_down_mult`` (None = the stored down projection is used as is).
        head_down_mult_ref_fan_in: ``config.head_down_mult_ref_fan_in``.
        norm_key: Final-norm gain key.

    Raises:
        KeyError: A required key is missing. ValueError: A shape / transform / ownership inconsistency.
    """
    p = f"heads.{group}."
    k = spec.head_slots
    if len(slots) != k:
        raise ValueError(f"{len(slots)} slot specs for head_slots={k}")
    names = sorted(str(d) for d in dataset_list)
    if len(names) != spec.num_datasets:
        raise ValueError(
            f"dataset_list has {len(names)} entries, spec.num_datasets={spec.num_datasets}"
        )
    ids = {n: i for i, n in enumerate(names)}

    def get(key: str) -> torch.Tensor:
        if key not in state_dict:
            raise KeyError(f"state_dict has no {key!r}")
        return state_dict[key]

    t: dict[str, Any] = {
        "g_final": get(norm_key),
        "w_gate": get(p + "head.gate_W"),
        "w_up": get(p + "head.up_W"),
        "w_down": get(p + "head.down_W"),
        "b_down": get(p + "head.down_b"),
    }
    inter = int(t["w_gate"].shape[2])
    ds = spec.num_datasets

    def table(prop: str, name: str, fill: float) -> torch.Tensor:
        key = f"{p}{prop}_transform.normalizer.{name}"
        if key in state_dict:
            return state_dict[key]
        return torch.full((k, ds), fill, dtype=torch.float64)

    t["e_mean"], t["e_std"] = table("energy", "mean_table", 0.0), table("energy", "rmsd_table", 1.0)
    t["f_mean"], t["f_std"] = table("forces", "mean_table", 0.0), table("forces", "rmsd_table", 1.0)
    t["s_mean"], t["s_std"] = table("stress", "mean_table", 0.0), table("stress", "rmsd_table", 1.0)
    rkey = p + "energy_transform.element_references.refs_table"
    t["e_refs"] = (
        state_dict[rkey]
        if rkey in state_dict
        else torch.zeros((k, ds, spec.num_elements), dtype=torch.float64)
    )

    owner = [-1] * ds
    for s, slot in enumerate(slots):
        owned = _owned(slot)
        if not owned:
            raise ValueError(
                f"slot {s} owns no datasets (declare `datasets` or a normalizer with dataset_stats)"
            )
        for name in owned:
            if name not in ids:
                raise KeyError(f"slot {s} routes dataset {name!r} which is not in dataset_list")
            if owner[ids[name]] not in (-1, s):
                raise ValueError(f"dataset {name!r} is claimed by slots {owner[ids[name]]} and {s}")
            owner[ids[name]] = s
    t["dataset_to_slot"] = torch.tensor(owner, dtype=torch.int64)
    t["eps"] = float(eps)
    t["down_scale"] = (
        1.0
        if head_down_mult is None
        else float(head_down_mult) * int(head_down_mult_ref_fan_in) / float(inter)
    )
    t["e_transform"] = _branch_transform(slots, "energy", ENERGY_TRANSFORMS)
    t["f_transform"] = _branch_transform(slots, "forces", FORCES_TRANSFORMS)
    t["s_transform"] = _branch_transform(slots, "stress", STRESS_TRANSFORMS)
    return t


@dataclass(frozen=True)
class HeadWeights:
    """The resident pack of one head group: contiguous device tensors plus derived ones. Build with
    :func:`prepare_head_weights` (outside any graph capture); the bundles only read it."""

    g_final: torch.Tensor  # (D,) fp32
    eps: float
    w_gate: torch.Tensor  # (K, D, I) fp32
    w_up: torch.Tensor  # (K, D, I) fp32
    w_down: torch.Tensor  # (K, I, OUT) fp32 as stored
    w_down_eff: torch.Tensor  # (K, I, OUT) fp32 = down_scale * w_down
    b_down: torch.Tensor  # (K, OUT) fp32
    down_scale: float
    e_mean: torch.Tensor  # (K, DS) fp64
    e_std: torch.Tensor
    e_refs: torch.Tensor  # (K, DS, Z) fp64
    e_refs_flat: torch.Tensor  # (K * DS * Z,) fp64 view of e_refs
    e_refs_small: (
        torch.Tensor | None
    )  # (K, DS, 110) fp64 for the small kernel (None if Z does not fit)
    f_mean: torch.Tensor  # (K, DS) fp64 (the small kernel)
    f_std: torch.Tensor
    s_mean: torch.Tensor
    s_std: torch.Tensor
    f_mean32: (
        torch.Tensor
    )  # (K, DS) fp32 (the chain: the model casts the table to the prediction dtype)
    f_std32: torch.Tensor
    s_mean32: torch.Tensor
    s_std32: torch.Tensor
    dataset_to_slot: torch.Tensor  # (DS,) int64
    refs_base: torch.Tensor  # (K, 1) int64: k * DS * Z
    e_transform: str
    f_transform: str
    s_transform: str
    slots: int
    hidden: int
    inter: int
    out: int
    datasets: int
    elements: int  # Z
    slot_of: tuple[int, ...]  # host copy of dataset_to_slot (plan-time slot hints)

    @property
    def device(self) -> torch.device:
        return self.g_final.device


def prepare_head_weights(
    tables: Mapping[str, Any], spec: ModelSpec, *, device: torch.device | str | None = None
) -> HeadWeights:
    """Table dict -> :class:`HeadWeights` on ``device`` (default: the ``g_final`` tensor's). Validates every shape
    against ``spec``; copies (the pack owns its storage, so a later weight update does not change a captured graph).

    Raises:
        ValueError / KeyError: A missing key, a shape that disagrees with the spec, an unsupported transform.
    """
    missing = [k for k in HEAD_TABLE_KEYS if k not in tables]
    if missing:
        raise KeyError(f"head tables are missing {missing}")
    dev = torch.device(device) if device is not None else torch.as_tensor(tables["g_final"]).device
    f32, f64, i64 = torch.float32, torch.float64, torch.int64

    def to(key: str, dtype: torch.dtype) -> torch.Tensor:
        return (
            torch.as_tensor(tables[key]).detach().to(device=dev, dtype=dtype).contiguous().clone()
        )

    k, d, ds, out = spec.head_slots, spec.hidden, spec.num_datasets, spec.head_outputs
    g, wg, wu, wd, bd = (
        to("g_final", f32),
        to("w_gate", f32),
        to("w_up", f32),
        to("w_down", f32),
        to("b_down", f32),
    )
    inter = int(wg.shape[2])
    want = {
        "g_final": (g, (d,)), "w_gate": (wg, (k, d, inter)), "w_up": (wu, (k, d, inter)),
        "w_down": (wd, (k, inter, out)), "b_down": (bd, (k, out)),
    }  # fmt: skip
    for name, (t, shape) in want.items():
        if tuple(t.shape) != shape:
            raise ValueError(
                f"head table {name!r}: shape {tuple(t.shape)} != {shape} (spec K={k} D={d} OUT={out})"
            )
    tabs = {n: to(n, f64) for n in ("e_mean", "e_std", "f_mean", "f_std", "s_mean", "s_std")}
    for n, t in tabs.items():
        if tuple(t.shape) != (k, ds):
            raise ValueError(f"head table {n!r}: shape {tuple(t.shape)} != ({k}, {ds})")
    refs = to("e_refs", f64)
    if refs.dim() != 3 or tuple(refs.shape[:2]) != (k, ds):
        raise ValueError(f"head table 'e_refs': shape {tuple(refs.shape)} != ({k}, {ds}, Z)")
    z = int(refs.shape[2])
    d2s = to("dataset_to_slot", i64)
    if tuple(d2s.shape) != (ds,):
        raise ValueError(f"head table 'dataset_to_slot': shape {tuple(d2s.shape)} != ({ds},)")
    e_t, f_t, s_t = (
        str(tables["e_transform"]),
        str(tables["f_transform"]),
        str(tables["s_transform"]),
    )
    for name, val, ok in (
        ("e", e_t, ENERGY_TRANSFORMS),
        ("f", f_t, FORCES_TRANSFORMS),
        ("s", s_t, STRESS_TRANSFORMS),
    ):
        if val not in ok:
            raise ValueError(f"{name}_transform {val!r} is outside the release head contract {ok}")
    scale = float(tables["down_scale"])
    small = None
    if spec.num_elements <= SMALL_REF_WIDTH:
        if z >= SMALL_REF_WIDTH:
            small = refs[..., :SMALL_REF_WIDTH].contiguous().clone()
        else:
            small = torch.nn.functional.pad(refs, (0, SMALL_REF_WIDTH - z)).contiguous()
    return HeadWeights(
        g_final=g, eps=float(tables["eps"]), w_gate=wg, w_up=wu, w_down=wd,
        w_down_eff=(wd * scale).contiguous() if scale != 1.0 else wd, b_down=bd, down_scale=scale,
        e_mean=tabs["e_mean"], e_std=tabs["e_std"], e_refs=refs, e_refs_flat=refs.reshape(-1), e_refs_small=small,
        f_mean=tabs["f_mean"], f_std=tabs["f_std"], s_mean=tabs["s_mean"], s_std=tabs["s_std"],
        f_mean32=tabs["f_mean"].to(f32), f_std32=tabs["f_std"].to(f32),
        s_mean32=tabs["s_mean"].to(f32), s_std32=tabs["s_std"].to(f32),
        dataset_to_slot=d2s,
        refs_base=(torch.arange(k, dtype=i64, device=dev) * (ds * z)).reshape(k, 1),
        e_transform=e_t, f_transform=f_t, s_transform=s_t,
        slots=k, hidden=d, inter=inter, out=out, datasets=ds, elements=z,
        slot_of=tuple(int(v) for v in d2s.cpu().tolist()),
    )  # fmt: skip
